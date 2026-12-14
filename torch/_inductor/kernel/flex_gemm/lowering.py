# mypy: allow-untyped-defs
"""Lower FlexGEMM HOP bodies and connect epilogue analysis to backend templates.

``flex_gemm_lowering`` is the main entry point. Non-QUACK dense requests execute
through ordinary Inductor lowering. Scaled-mm requires the QUACK fused path.
See ``lower_quack_flex_gemm`` for the template flow.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import logging
from typing import Any, cast, Literal, TYPE_CHECKING

import sympy

import torch
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch._higher_order_ops.flex_gemm import (
    _ROWWISE,
    _SUPPORTED_FLEX_GEMM_OP_NAMES,
    flex_gemm_body_gemm_op,
    flex_gemm_hop,
    FLEX_GEMM_OP_SPECS,
    FLEX_GEMM_QUACK_ONLY_OPS,
    resolve_flex_gemm_backend,
    validate_scaled_grouped_mm,
    validate_scaled_mm,
)
from torch._inductor import config
from torch._logging import warning_once
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.operator_schemas import normalize_function
from torch.utils._ordered_set import OrderedSet

from ... import ir
from ...codegen.subgraph import inline_subgraph_to_ir_nodes
from ...decomposition import select_decomp_table
from ...heuristics.template.flex_gemm import (
    flex_gemm_default_config,
    flex_gemm_search_space,
    QuackConfigKey,
)
from ...ir import IRNode, TensorBox
from ...lowering import (
    constant_pad_nd,
    empty_strided,
    expand,
    fallback_handler,
    process_subgraph_nodes,
    register_lowering,
    view,
)
from ...utils import _IntLike, ceildiv, is_bf16x9_matmul, is_windows
from ..gemm_epilogue_utils import statically_known_equal, statically_known_shape_equal
from .constraints import (
    aux_output_shape_error,
    FLEX_GEMM_CAPTURE_SHAPE_ERROR,
    FlexGemmOutputContraction,
    FlexGemmOutputExpansion,
    LOCAL_REDUCE_DENSE_MM_SCOPE_ERROR,
)
from .debug import (
    format_flex_gemm_analysis,
    format_flex_gemm_analysis_details,
    format_flex_gemm_config_candidates,
    format_flex_gemm_lowering_plan,
    format_flex_gemm_problem,
    log_flex_gemm_artifact,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..gemm_epilogue_analysis import GemmLocalReduceAnalysis
    from .fx_cutedsl_codegen import FlexGemmEpilogueAnalysis
    from .template import FlexGemmEpilogueConfig


log = logging.getLogger(__name__)


def decompose_nvgemm_additive_gemm(graph_module: torch.fx.GraphModule) -> None:
    graph = graph_module.graph
    changed = False
    for node in list(graph.nodes):
        if node.target not in (
            torch.ops.aten.addmm.default,
            torch.ops.aten.baddbmm.default,
        ):
            continue
        bias, mat1, mat2 = node.args[:3]
        alpha = node.kwargs.get("alpha", 1.0)
        beta = node.kwargs.get("beta", 1.0)
        gemm_target = (
            torch.ops.aten.mm.default
            if node.target is torch.ops.aten.addmm.default
            else torch.ops.aten.bmm.default
        )
        with graph.inserting_before(node):
            result = graph.call_function(gemm_target, (mat1, mat2))
            if alpha != 1:
                result = graph.call_function(torch.ops.aten.mul.Tensor, (result, alpha))
            if beta != 0:
                if beta != 1:
                    bias = graph.call_function(torch.ops.aten.mul.Tensor, (bias, beta))
                result = graph.call_function(torch.ops.aten.add.Tensor, (result, bias))
        result.meta = node.meta
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        changed = True
    if changed:
        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()


def check_quack_fp32_operand(gemm_arg: TensorBox) -> None:
    """Reject CUDA float32 GEMMs unless the matmul policy permits TF32."""
    precision = torch.backends.cuda.matmul.fp32_precision
    if (
        gemm_arg.get_dtype() is not torch.float32
        or gemm_arg.get_device_or_error().type != "cuda"
        or precision == "tf32"
    ):
        return
    raise NotImplementedError(
        "FlexGEMM QUACK computes float32 GEMM operands in TF32, but "
        f"torch.backends.cuda.matmul.fp32_precision is {precision!r}; "
        "opt in with torch.set_float32_matmul_precision('high') or use bfloat16/float16 operands"
    )


def is_quack_sm90(gemm_arg: TensorBox) -> bool:
    """Whether QuACK runs this GEMM with its SM90 (WGMMA) mainloop."""
    device = gemm_arg.get_device_or_error()
    if device.type != "cuda" or not has_flex_gemm_quack():
        return False
    # get_device_capacity imports CuTeDSL.
    from torch._vendor.quack.cute_dsl_utils import get_device_capacity

    return get_device_capacity(device)[0] == 9


def check_quack_sm90_operands(gemm_arg: TensorBox, blockscaled: bool) -> None:
    """Reject operands QuACK's SM90 (WGMMA) mainloop cannot compute."""
    if not blockscaled and gemm_arg.get_dtype() is not torch.float32:
        return
    if not is_quack_sm90(gemm_arg):
        return
    if blockscaled:
        raise NotImplementedError(
            "FlexGEMM QUACK block-scaled GEMMs require SM100, SM110, or SM120; "
            "SM90 has no block-scaled MMA"
        )
    raise NotImplementedError(
        "FlexGEMM QUACK float32 (TF32) GEMMs are not supported on SM90; "
        "use bfloat16/float16 operands"
    )


def has_flex_gemm_quack() -> bool:
    """Whether the vendored QuACK backend can import its CuTeDSL dependencies."""
    return (
        importlib.util.find_spec("cutlass") is not None
        and importlib.util.find_spec("tvm_ffi") is not None
    )


# QuACK aux outputs, local reductions, and 2-D-only capture forms are
# validated for these 2-D, bias-free GEMMs only; bmm additionally supports
# batch-aware captures, and grouped GEMMs reject features varlen-M lacks.
_QUACK_EPILOGUE_FEATURE_OPS = (
    torch.ops.aten.mm.default,
    torch.ops.aten._scaled_mm_v2.default,
    torch.ops.aten._grouped_mm.default,
    torch.ops.aten._scaled_grouped_mm_v2.default,
)
QUACK_EPILOGUE_FEATURE_OPS = frozenset(_QUACK_EPILOGUE_FEATURE_OPS)
QUACK_EPILOGUE_FEATURE_OPS_NAMES = ", ".join(
    f"aten.{op._opname}" for op in _QUACK_EPILOGUE_FEATURE_OPS
)


@dataclasses.dataclass(frozen=True)
class QuackScaledContract:
    """One traced scaled GEMM call resolved to QuACK main-loop inputs.

    ``format`` is the shared block-scaled format, or None when the main loop is
    a plain fp8 GEMM. ``gemm_inputs`` is (A, B), then (SFA, SFB) for a
    block-scaled format, then ``offs`` for grouped calls, in template-input
    order. ``mainloop_scales`` pairs each scale the epilogue multiplies into
    the fp32 accumulator with its operand kind: NVFP4 global scales and shared
    TensorWise scales are ``scalar``, per-group TensorWise scales are
    ``group_scalar``, and RowWise scales are ``col`` (A) and ``group_row`` (B).
    """

    format: str | None
    gemm_inputs: tuple[torch.fx.Node, ...]
    mainloop_scales: tuple[tuple[torch.fx.Node, str], ...] = ()


def quack_blockscaled_contract(gemm_fx_node: torch.fx.Node) -> QuackScaledContract:
    """Resolve the traced native call to the fused block-scaled input contract."""
    normalized = normalize_function(
        torch.ops.aten._scaled_mm_v2.default,
        gemm_fx_node.args,
        gemm_fx_node.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    if normalized is None:
        raise AssertionError("aten._scaled_mm_v2 arguments must bind to its schema")
    call = normalized.kwargs
    if call["bias"] is not None or call["contraction_dim"] or call["use_fast_accum"]:
        raise NotImplementedError(
            "FlexGEMM scaled-mm does not support bias, custom contraction, or fast accumulation"
        )
    scale_a, scale_b = tuple(call["scale_a"]), tuple(call["scale_b"])
    format_name = validate_scaled_mm(
        call["input"].meta["val"],
        call["mat2"].meta["val"],
        [node.meta["val"] for node in scale_a],
        [node.meta["val"] for node in scale_b],
        call["recipe_a"],
        call["recipe_b"],
        call["swizzle_a"],
        call["swizzle_b"],
    )
    return QuackScaledContract(
        format_name,
        (call["input"], call["mat2"], scale_a[0], scale_b[0]),
        tuple((scale, "scalar") for scale in (*scale_a[1:], *scale_b[1:])),
    )


def quack_scaled_grouped_mm_contract(
    gemm_fx_node: torch.fx.Node,
) -> QuackScaledContract:
    """Resolve a traced aten._scaled_grouped_mm_v2 call to QuACK varlen-M inputs."""
    normalized = normalize_function(
        torch.ops.aten._scaled_grouped_mm_v2.default,
        gemm_fx_node.args,
        gemm_fx_node.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    if normalized is None:
        raise AssertionError(
            "aten._scaled_grouped_mm_v2 arguments must bind to its schema"
        )
    call = normalized.kwargs
    if (
        call["offs"] is None
        or call["bias"] is not None
        or call["contraction_dim"]
        or call["use_fast_accum"]
    ):
        raise NotImplementedError(
            "FlexGEMM scaled grouped GEMMs require offs and do not support bias, "
            "custom contraction, or fast accumulation"
        )
    scale_a, scale_b = tuple(call["scale_a"]), tuple(call["scale_b"])
    mat_a = call["input"].meta["val"]
    format_name = validate_scaled_grouped_mm(
        mat_a,
        call["mat2"].meta["val"],
        [node.meta["val"] for node in scale_a],
        [node.meta["val"] for node in scale_b],
        call["recipe_a"],
        call["recipe_b"],
        call["swizzle_a"],
        call["swizzle_b"],
        call["offs"].meta["val"],
        call["out_dtype"],
    )
    if mat_a.stride(-1) != 1:
        raise NotImplementedError("FlexGEMM varlen-M requires k-major A")
    if format_name is not None:
        return QuackScaledContract(
            format_name,
            (call["input"], call["mat2"], scale_a[0], scale_b[0], call["offs"]),
        )
    if tuple(call["recipe_a"]) == (_ROWWISE,):
        kinds = ("col", "group_row")
    else:
        kinds = tuple(
            "scalar" if scale.meta["val"].numel() == 1 else "group_scalar"
            for scale in (scale_a[0], scale_b[0])
        )
    scales = tuple(zip((scale_a[0], scale_b[0]), kinds, strict=True))
    # The epilogue binds each placeholder once, with its main-loop kind, so an
    # epilogue read of a vector scale would broadcast along the wrong axis.
    if any(
        kind != "scalar" and any(user is not gemm_fx_node for user in node.users)
        for node, kind in scales
    ):
        raise NotImplementedError(
            "FlexGEMM epilogue_fn cannot read a RowWise or per-group TensorWise "
            "scale that the GEMM also consumes; capture a copy instead"
        )
    return QuackScaledContract(
        None, (call["input"], call["mat2"], call["offs"]), scales
    )


def quack_varlen_m_scale_layout(
    scale: torch.Tensor, offs: torch.Tensor, mat_a: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build QuACK's padded varlen-M A scales and ``[0, *offs]`` boundaries.

    ``F.scaled_grouped_mm`` packs each group's SWIZZLE_32_4_4 row tiles (128
    rows of ``4 * ceil(K / 128)`` bytes) back to back, so group ``g`` starts at
    tile ``sum(tiles_j for j < g)`` with ``tiles_j = ceil(m_j / 128)``. QuACK
    reads group ``g`` at tile ``ds_g = cu_seqlens[g] // 128 + g``
    (``VarlenManager.offset_batch_SFA``), a bound computable from offsets alone
    that leaves gaps. Whole tiles move, including each group's padding rows; gap
    tiles are zero-filled, and rows that an undersized ``scale`` lacks read as
    E8M0 NaN (0xFF). Scale bytes past the last whole row are ignored, so any
    public column count (for example ``K // 32``) works.

    ``ds`` strictly increases and the destination ranges ``[ds_g, ds_g + tiles_g)``
    are ordered, so tile ``t`` belongs to the last group with ``ds_g <= t``.
    Counting those groups and summing the tiles before them takes one
    reduction over groups, which measured faster than a scan plus a search.
    This is plain PyTorch, so it also runs eagerly on 8-byte aligned scale
    storage; ``lower_quack_varlen_m_scale_layout`` inlines it as Inductor IR.
    Returns flat uint8 scale storage and int32 ``cu_seqlens``.
    """
    groups = offs.shape[0]
    cu_seqlens = F.pad(offs, (1, 0))
    starts = cu_seqlens[:-1].long()
    group_tiles = (offs - starts + 127) // 128
    dst_starts = starts // 128 + torch.arange(groups, device=offs.device)
    tile = torch.arange((mat_a.shape[0] + 127) // 128 + groups, device=offs.device)
    owned = dst_starts <= tile[:, None]
    owner = owned.sum(1) - 1
    src_start = (owned * F.pad(group_tiles[:-1], (1, 0))).sum(1)
    offset = tile - dst_starts[owner]
    # Copy rows as the widest words that divide them; an appended all-0xFF row
    # backs the rows an undersized scale lacks.
    row_bytes = (mat_a.shape[1] + 127) // 128 * 4
    word = torch.int64 if row_bytes % 8 == 0 else torch.int32
    flat = scale.contiguous().view(torch.uint8).flatten()
    rows = flat[: flat.shape[0] // row_bytes * row_bytes].view(-1, row_bytes)
    rows = F.pad(rows.view(word), (0, 0, 0, 1), value=-1)
    src_row = (src_start + offset)[:, None] * 128 + torch.arange(
        128, device=offs.device
    )
    in_group = (offset < group_tiles[owner])[:, None, None]
    words = torch.where(in_group, rows[src_row.clamp(max=rows.shape[0] - 1)], 0)
    return words.view(torch.uint8).flatten(), cu_seqlens


def lower_quack_varlen_m_scale_layout(
    scale: TensorBox, offs: TensorBox, mat_a: TensorBox
) -> tuple[TensorBox, TensorBox]:
    """Trace ``quack_varlen_m_scale_layout`` and inline it as fusible Inductor IR."""
    from torch._inductor.virtualized import V

    # The word view falls back to aten.view.dtype on the scale's storage, which
    # needs an aligned start. Graph inputs aligned at compile time are realigned at
    # runtime, and buffers Inductor computes get their own allocation unless they
    # reuse an unaligned buffer in place. Anything else (constants, extern kernel
    # outputs, buffers placed inside another buffer) gets an eager clone before any
    # pointwise copy: such a copy could be computed in place over an unaligned
    # source, and Triton assumes constants are aligned.
    owner = storage_owner(scale)
    trusted = not isinstance(owner, ir.Buffer) or (
        isinstance(owner, (ir.ComputedBuffer, ir.InputBuffer))
        and not isinstance(owner, ir.ConstantBuffer)
        and isinstance(owner.get_layout(), (ir.FixedLayout, ir.FlexibleLayout))
        and owner.get_name() not in V.graph.unaligned_buffers
    )
    if trusted:
        scale = cast(TensorBox, ir.ExternKernel.require_contiguous(scale))
        trusted = not may_compute_in_place_over_unaligned(storage_owner(scale))
    if not trusted or not V.graph.sizevars.statically_known_multiple_of(
        scale.get_layout().offset, 8
    ):
        scale = cast(
            TensorBox,
            fallback_handler(torch.ops.aten.clone.default, add_to_fallback_set=False)(
                scale, memory_format=torch.contiguous_format
            ),
        )
    inputs = [scale, offs, mat_a]
    with V.fake_mode:
        graph = make_fx(
            quack_varlen_m_scale_layout,
            decomposition_table=select_decomp_table(),
            tracing_mode="symbolic",
        )(*(ir.ir_node_to_tensor(node) for node in inputs))
    return inline_subgraph_to_ir_nodes(graph, inputs, "quack_varlen_m_scale_layout")


def storage_owner(node: IRNode) -> IRNode:
    """The buffer, or unrealized computation, under any boxes and views."""
    while isinstance(node, (ir.MutableBox, ir.BaseView)):
        node = node.data
    return node


def may_compute_in_place_over_unaligned(buffer: IRNode) -> bool:
    """Whether the scheduler could compute ``buffer`` in place over an unaligned buffer.

    A kernel can take over the storage of a same-dtype buffer or donated input it
    reads for the last time, which may itself have taken over another, and inherits
    an unaligned start only at codegen. As for the scale itself, buffers no kernel
    computed, such as extern outputs, count as unaligned. Sizes are not compared,
    since upstream layouts may not be final yet.
    """
    from torch._inductor.virtualized import V

    pending = [buffer] if isinstance(buffer, ir.ComputedBuffer) else []
    seen: OrderedSet[str] = OrderedSet()
    while pending:
        node = pending.pop()
        # The store's reads, which cover every input of a multi-output scan.
        for name in (dep.name for dep in node.get_read_writes().reads):
            read = V.graph.name_to_buffer.get(name)
            if read is None:
                read = V.graph.graph_inputs_original.get(name)
            if (
                name in seen
                or not isinstance(read, ir.Buffer)
                or read.get_dtype() != node.get_dtype()
                # Other graph inputs are never reused.
                or (
                    isinstance(read, ir.InputBuffer)
                    and not isinstance(read, ir.DonatedBuffer)
                )
            ):
                continue
            if name in V.graph.unaligned_buffers or not isinstance(
                read, (ir.ComputedBuffer, ir.DonatedBuffer)
            ):
                return True
            seen.add(name)
            if isinstance(read, ir.ComputedBuffer):
                pending.append(read)
    return False


def quack_grouped_mm_contract(
    gemm_fx_node: torch.fx.Node,
) -> tuple[tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node], Literal["m", "k"]]:
    """Resolve grouped_mm operands and the axis segmented by ``offs[E]`` end offsets.

    Varlen-M uses k-major A ``[total_m, K]`` and B ``[E, K, N]``. Varlen-K
    uses m-major A ``[M, total_k]`` and n-major B ``[total_k, N]`` for wgrad.
    """
    normalized = normalize_function(
        torch.ops.aten._grouped_mm.default,
        gemm_fx_node.args,
        gemm_fx_node.kwargs,
        normalize_to_only_use_kwargs=True,
    )
    if normalized is None:
        raise AssertionError("aten._grouped_mm arguments must bind to its schema")
    call = normalized.kwargs
    mat_a, mat_b, offs = call["input"], call["mat2"], call["offs"]
    if offs is None or call["bias"] is not None or call["out_dtype"] is not None:
        raise NotImplementedError(
            "FlexGEMM QUACK grouped_mm requires offs and no bias or out_dtype"
        )
    # aten._grouped_mm's meta already requires contiguous 1-D int32 offs.
    a_meta, b_meta = (node.meta["val"] for node in (mat_a, mat_b))
    if (
        a_meta.ndim != 2
        or b_meta.ndim not in (2, 3)
        or a_meta.dtype not in (torch.bfloat16, torch.float16)
        or b_meta.dtype is not a_meta.dtype
    ):
        raise NotImplementedError(
            "FlexGEMM QUACK grouped_mm supports only bf16/fp16 2-D A and 2-D or 3-D B"
        )
    if b_meta.ndim == 3:
        if a_meta.stride(-1) != 1:
            raise NotImplementedError("FlexGEMM varlen-M requires k-major A")
        return (mat_a, mat_b, offs), "m"
    if a_meta.stride(-2) != 1 or b_meta.stride(-1) != 1:
        raise NotImplementedError(
            "FlexGEMM varlen-K requires m-major A [M, total_k] and n-major B [total_k, N]"
        )
    if a_meta.shape[-1] != b_meta.shape[-2]:
        raise NotImplementedError("FlexGEMM varlen-K requires equal reduction extents")
    return (mat_a, mat_b, offs), "k"


def flex_gemm_cu_seqlens_benchmark_input(
    node: IRNode, total_length: _IntLike
) -> torch.Tensor:
    """Build evenly spaced M/K boundaries for autotune benchmarks."""
    from torch._inductor.virtualized import V

    sizevars = V.graph.sizevars
    return torch.linspace(
        0,
        sizevars.optimization_hint(total_length),
        sizevars.optimization_hint(node.get_size()[0]),
        dtype=torch.int32,
        device=node.get_device_or_error(),
    )


def flex_gemm_tensor_placeholders(
    graph_module: torch.fx.GraphModule,
) -> list[torch.fx.Node]:
    """Return placeholders QuACK can bind as tensor epilogue arguments.

    FlexGEMM identifies the GEMM A/B inputs from the mm node, then treats the
    remaining tensor-valued placeholders as closed-over epilogue tensors. Scalar
    SymInt placeholders are shape values, not tensor arguments; the current QuACK
    FlexGEMM entrypoint has no scalar epilogue-argument slots for them.
    """
    return [
        node
        for node in graph_module.graph.nodes
        if node.op == "placeholder" and isinstance(node.meta.get("val"), torch.Tensor)
    ]


def flex_gemm_epilogue_arg_placeholders(
    graph_module: torch.fx.GraphModule, gemm_fx_node: torch.fx.Node
) -> tuple[torch.fx.Node, ...]:
    """Find tensor inputs captured by epilogue loads, excluding GEMM operands."""
    gemm_placeholders = OrderedSet(
        arg
        for arg in pytree.tree_leaves((gemm_fx_node.args, gemm_fx_node.kwargs))
        if isinstance(arg, torch.fx.Node)
    )
    return tuple(
        node
        for node in flex_gemm_tensor_placeholders(graph_module)
        if node not in gemm_placeholders
    )


def infer_flex_gemm_epilogue_arg_kinds(
    gemm_op: torch._ops.OpOverload,
    epilogue_args: Sequence[IRNode],
    output_size: list[Any],
) -> tuple[str, ...]:
    """Classify realized captured epilogue tensors for static wrapper kwargs.

    bmm captures may carry a leading batch dim: ``[B, 1, N]`` rows and
    ``[B, M, 1]`` columns are read per batch, ``[1, 1, N]`` / ``[1, M, 1]`` /
    ``[1, 1, 1]`` are shared by every batch, and tiles must be ``[B, M, N]``.
    """
    if not epilogue_args:
        return ()
    batched = gemm_op is torch.ops.aten.bmm.default
    if gemm_op not in QUACK_EPILOGUE_FEATURE_OPS and not batched:
        raise NotImplementedError(
            "FlexGEMM generated epilogues with captured tensor reads currently "
            "support only aten.mm, aten.bmm, aten._scaled_mm_v2, aten._grouped_mm "
            "and aten._scaled_grouped_mm_v2"
        )
    m, n = output_size[-2], output_size[-1]
    shared_leads = ([], [1]) if batched else ([],)
    vector_leads = (*shared_leads, output_size[:-2]) if batched else shared_leads

    def matches(
        size: Sequence[Any], leads: Sequence[Sequence[Any]], inner: Sequence[Any]
    ) -> bool:
        return any(
            statically_known_shape_equal(size, [*lead, *inner]) for lead in leads
        )

    epilogue_arg_kinds = []
    for epilogue_arg in epilogue_args:
        epilogue_arg_size = epilogue_arg.get_size()
        if matches(epilogue_arg_size, shared_leads, [1, 1]):
            epilogue_arg_kinds.append("scalar")
        elif statically_known_shape_equal(epilogue_arg_size, output_size):
            epilogue_arg_kinds.append("tile")
        elif not batched and statically_known_shape_equal(
            epilogue_arg_size, [*output_size[:-1], 2 * n]
        ):
            # Two lanes interleaved along N, read as ``h.view(..., N, 2)[..., j]``.
            epilogue_arg_kinds.append("interleaved")
        elif matches(epilogue_arg_size, vector_leads, [1, n]):
            epilogue_arg_kinds.append("row")
        elif matches(epilogue_arg_size, vector_leads, [m, 1]):
            epilogue_arg_kinds.append("col")
        else:
            raise NotImplementedError(
                f"{FLEX_GEMM_CAPTURE_SHAPE_ERROR}; got {list(epilogue_arg_size)} "
                f"against GEMM output {list(output_size)}"
            )
    return tuple(epilogue_arg_kinds)


def widen_row_capture(arg: TensorBox, group: int) -> TensorBox:
    """Repeat a ``[1, n]`` row capture ``group`` times per column: ``[1, n * group]``."""
    n = arg.get_size()[-1]
    return view(expand(view(arg, [n, 1]), [n, group]), [1, n * group])


def require_lane_domain_row_captures(
    analysis: GemmLocalReduceAnalysis,
    gemm: torch.fx.Node,
    rows: Sequence[torch.fx.Node],
) -> None:
    """Reject row captures an output contraction would read at the wrong column.

    ``widen_row_capture`` maps physical column ``c`` to ``row[c // group]``, which
    matches eager only where the row meets selected lanes (logical columns).
    Capture-only pointwise math and views keeping a ``[n]`` / ``[1, n]`` / ``[m, n]``
    shape stay in logical columns; any other view or a use against physical GEMM
    columns (such as ``acc.view(m, 2, n) * row``) is rejected.
    """
    from .quack_reductions import (
        is_pointwise_node,
        squeeze_source_node,
        tensor_meta_shape,
    )

    m = gemm.meta["val"].shape[0]
    for row in rows:
        n = row.meta["val"].shape[-1]
        pending, seen = [row], OrderedSet[torch.fx.Node]()
        while pending:
            for user in pending.pop().users:
                if user in seen or user.op == "output":
                    continue
                seen.add(user)
                if analysis.graph.depends_on(user, gemm):
                    if user not in analysis.lane_domains:
                        raise NotImplementedError(
                            f"FlexGEMM output contractions read row capture {row.name} "
                            "only against selected lanes, not physical GEMM columns"
                        )
                    continue
                shape = tensor_meta_shape(user)
                if not (
                    is_pointwise_node(user)
                    or user.target in CAPTURE_RESHAPE_TARGETS
                    or squeeze_source_node(user) is not None
                ) or not any(
                    shape is not None and statically_known_shape_equal(shape, allowed)
                    for allowed in ((n,), (1, n), (m, n))
                ):
                    raise NotImplementedError(
                        f"FlexGEMM output contractions read row capture {row.name} "
                        f"only through pointwise ops and [n] / [1, n] / [m, n] views; got {user.format_node()}"
                    )
                pending.append(user)


def validate_flex_gemm_matrix_layout(name: str, layout: ir.Layout) -> None:
    """Reject matrix layouts that cannot satisfy QuACK's TMA argument ABI."""
    from torch._inductor.virtualized import V

    if any(statically_known_equal(size, 0) for size in layout.size):
        return
    stride = layout.stride
    unit = len(stride) - (1 if statically_known_equal(stride[-1], 1) else 2)
    alignment = max(16 // layout.dtype.itemsize, 1)
    aligned = sympy.And(
        sympy.Eq(stride[unit], 1),
        *(sympy.Eq(s % alignment, 0) for dim, s in enumerate(stride) if dim != unit),
    )
    if not V.graph.sizevars.expect_true(aligned):
        raise NotImplementedError(
            f"FlexGEMM QUACK {name} requires a unit-stride matrix dimension and "
            f"16-byte aligned outer strides; got {stride} for {layout.dtype}"
        )


def is_tma_loadable(arg: IRNode, unit_dims: Sequence[int], alignment: int) -> bool:
    """Whether one of the negative ``unit_dims`` has unit stride and every other
    stride is a multiple of ``alignment`` elements."""
    from torch._inductor.virtualized import V

    stride = arg.maybe_get_stride()
    if stride is None:
        return False
    return any(
        statically_known_equal(stride[unit], 1)
        and all(
            V.graph.sizevars.statically_known_multiple_of(s, alignment)
            for dim, s in enumerate(stride)
            if dim != len(stride) + unit
        )
        for unit in unit_dims
    )


def require_k_major(arg: TensorBox, k_dim: int, order: list[int]) -> TensorBox:
    """Give a GEMM operand unit stride along K, keeping fixed layouts TMA loads as is.

    The contract checked FX strides, but a pointwise producer realizes in its own
    layout. Kept layouts include broadcasts such as a weight shared by every group,
    unless the base may be unaligned, including a buffer placed inside another whose
    offset only its backing view knows; the ordering then copies such a broadcast.
    """
    if (
        ir.is_storage_and_layout(arg)
        and isinstance(arg.get_layout(), ir.FixedLayout)
        and not isinstance(storage_owner(arg).get_layout(), ir.NonOwningLayout)
        and not ir.is_unaligned(arg)
        and is_tma_loadable(arg, (k_dim,), max(16 // arg.get_dtype().itemsize, 1))
    ):
        return arg
    return cast(TensorBox, ir.ExternKernel.require_stride_order(arg, order))


def require_tma_loadable_tile_captures(
    epilogue_args: list[TensorBox], epilogue_arg_kinds: Sequence[str]
) -> list[TensorBox]:
    """Give tile and interleaved captures a layout QuACK's TMA load can read in place.

    A tile load needs a 16-byte aligned base, one unit-stride matrix dim, and aligned outer strides;
    an interleaved load pairs adjacent N columns, so it must be N-major. Views
    such as ``h.view(m, n, 2)[..., 0]`` lack a unit-stride matrix dim and are copied to a
    contiguous layout here instead of failing QuACK's launch-time stride check.
    The copy's row stride is padded to the alignment, so an unaligned N (a bf16
    ``[m, 12]`` tile) stays loadable.
    Row-strided views such as ``h[:, :n]`` load in place when their base and row stride
    are aligned. Unknown producer layouts are constrained to padded strides; symbolic
    layouts can specialize on stride divisibility.
    """
    from torch._inductor.virtualized import V

    sizevars = V.graph.sizevars
    unit_dims = {"tile": (-1, -2), "interleaved": (-1,)}
    out = []
    for arg, kind in zip(epilogue_args, epilogue_arg_kinds, strict=True):
        if kind in ("row", "col", "group_row", "group_scalar"):
            if ir.is_unaligned(arg):
                arg = ir.ExternKernel.copy_input(arg)
            if len(arg.get_size()) == 3:
                # QuACK's batched vector ABI requires unit vector stride and
                # a batch stride divisible by 4 elements after squeezing.
                vector_dim = -1 if kind == "row" else -2
                stride = arg.maybe_get_stride()
                if (
                    stride is None
                    or not statically_known_equal(stride[vector_dim], 1)
                    or not sizevars.statically_known_multiple_of(stride[0], 4)
                ):
                    padded = list(arg.get_size())
                    padded[vector_dim] = ceildiv(padded[vector_dim], 4) * 4
                    arg = cast(
                        TensorBox,
                        ir.ExternKernel.require_exact_strides(
                            arg, ir.FlexibleLayout.contiguous_strides(padded)
                        ),
                    )
            else:
                arg = cast(TensorBox, ir.ExternKernel.require_contiguous(arg))
        alignment = max(16 // arg.get_dtype().itemsize, 1)
        if kind in unit_dims and ir.is_unaligned(arg):
            arg = ir.ExternKernel.copy_input(arg)
        if kind in unit_dims and not is_tma_loadable(arg, unit_dims[kind], alignment):
            *outer, n = arg.get_size()
            padded = [*outer, ceildiv(n, alignment) * alignment]
            arg = cast(
                TensorBox,
                ir.ExternKernel.require_exact_strides(
                    arg, ir.FlexibleLayout.contiguous_strides(padded)
                ),
            )
        out.append(arg)
    return out


CAPTURE_RESHAPE_TARGETS = frozenset(
    (
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
    )
)


def capture_reshape_shape(node: torch.fx.Node) -> tuple[Any, ...] | None:
    """Return the shape a body reshape gives a captured tensor, else None."""
    meta = node.meta.get("val")
    if node.target not in CAPTURE_RESHAPE_TARGETS or not isinstance(meta, torch.Tensor):
        return None
    return tuple(meta.shape)


def flex_gemm_1d_capture_shape(
    node: torch.fx.Node, m: Any, n: Any
) -> tuple[Any, Any] | None:
    """Return the [1, N] / [M, 1] / [1, 1] reading of one 0-D or 1-D capture.

    ``w[:, None]`` reads a length-M capture as a column; direct broadcasting and
    ``w[None, :]`` read a length-N capture as a row, so an [N] capture with
    M == N follows ``acc + w`` semantics. Return ``None`` when the length fits
    neither reading, leaving the capture for the later shape check.
    """
    meta = node.meta["val"]
    if meta.ndim > 1:
        return None
    length = meta.numel()
    if statically_known_equal(length, 1):
        return (1, 1)
    column_uses = [
        (shape := capture_reshape_shape(user)) is not None
        and statically_known_shape_equal(shape, (length, 1))
        for user in node.users
    ]
    if all(column_uses):
        return (m, 1) if statically_known_equal(length, m) else None
    if any(column_uses):
        raise NotImplementedError(
            f"FlexGEMM capture {node.name} is used as both a row and a column"
        )
    return (1, n) if statically_known_equal(length, n) else None


def normalize_flex_gemm_1d_captures(
    graph_module: torch.fx.GraphModule,
    placeholders: Sequence[torch.fx.Node],
    epilogue_args: list[TensorBox],
    gemm_shape: Sequence[Any],
) -> list[TensorBox]:
    """Rewrite 0-D/1-D captures to the 2-D broadcast views QuACK binds.

    The placeholder metadata and the realized template input become the 2-D
    view, and body reshapes producing that view fold into the placeholder so
    ``w[None, :]`` inside the epilogue lowers like a hoisted ``[1, N]`` capture.
    """
    m, n = gemm_shape[-2:]
    normalized = list(epilogue_args)
    changed = False
    for index, (node, arg) in enumerate(zip(placeholders, epilogue_args, strict=True)):
        shape = flex_gemm_1d_capture_shape(node, m, n)
        if shape is None:
            continue
        for user in tuple(node.users):
            user_shape = capture_reshape_shape(user)
            if user_shape is not None and statically_known_shape_equal(
                user_shape, shape
            ):
                user.replace_all_uses_with(node)
                graph_module.graph.erase_node(user)
        node.meta["val"] = node.meta["val"].view(shape)
        normalized[index] = view(arg, ir.convert_shape_to_inductor(shape))
        changed = True
    if changed:
        graph_module.graph.lint()
        graph_module.recompile()
    return normalized


def _capture_view_preserves_axes(
    source_shape: Sequence[Any], result_shape: Sequence[Any], *, bmm_captures: bool
) -> bool:
    """Whether an aliased view preserves broadcast axes (and grouped/interleaved splits)."""
    src, dst = list(source_shape), list(result_shape)
    for shape in (src, dst):
        while shape and statically_known_equal(shape[0], 1):
            shape.pop(0)
    if statically_known_shape_equal(src, dst):
        return True
    if bmm_captures or not src or len(dst) != len(src) + 1:
        return False
    # Allow N-D captures split along the row or column axis for grouped
    # reductions or interleaved loads (e.g. [1, N] -> [N/g, g], [E, M, 2N] -> [E, M, N, 2]).
    if statically_known_shape_equal(src[:-1], dst[:-2]) and statically_known_equal(
        dst[-2] * dst[-1], src[-1]
    ):
        return statically_known_equal(src[-1], 1) or not statically_known_equal(
            dst[-1], 1
        )
    return (
        len(src) >= 2
        and statically_known_shape_equal(src[:-2], dst[:-3])
        and statically_known_equal(dst[-1], src[-1])
        and statically_known_equal(dst[-3] * dst[-2], src[-2])
    )


def validate_flex_gemm_epilogue_views(
    graph_module: torch.fx.GraphModule,
    epilogue_analysis: FlexGemmEpilogueAnalysis,
    *,
    bmm_captures: bool,
) -> None:
    """Views lower as aliases, so they must preserve dtype and capture axes.

    Non-terminal dtype views are dropped by codegen for every GEMM op; capture
    views that flip or flatten broadcast axes would read captures along the
    wrong axis. Terminal output storage views are exempt; output plans own those.
    """
    from ..gemm_epilogue_codegen import _cute_op_name, ALIASED_VIEW_OPS

    graph = epilogue_analysis.local_reduce.graph
    gemm_node = epilogue_analysis.gemm
    storage_nodes = epilogue_analysis.outputs.output_storage_nodes
    for node in graph_module.graph.nodes:
        if (
            node.op != "call_function"
            or _cute_op_name(node.target) not in ALIASED_VIEW_OPS
            or node in storage_nodes
        ):
            continue
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            continue
        source_meta, result_meta = source.meta["val"], node.meta["val"]
        gemm_derived = graph.depends_on(source, gemm_node)
        dtype_changed = source_meta.dtype != result_meta.dtype
        shape_invalid = (bmm_captures or not gemm_derived) and not (
            _capture_view_preserves_axes(
                source_meta.shape, result_meta.shape, bmm_captures=bmm_captures
            )
        )
        if dtype_changed or shape_invalid:
            if not gemm_derived:
                fix = "reshape or reinterpret captures before the FlexGEMM call"
            elif dtype_changed:
                fix = "GEMM-derived dtype views must be terminal"
            else:
                fix = (
                    "with bmm captures, GEMM-derived views must keep the [B, M, N] axes"
                )
            raise NotImplementedError(
                f"FlexGEMM epilogue views must preserve broadcast axes and dtype; {fix}"
            )


def validate_flex_gemm_aux_outputs(
    gemm_op: torch._ops.OpOverload,
    aux_outputs: tuple[torch.fx.Node, ...],
    output_size: Sequence[_IntLike],
) -> tuple[Any, ...]:
    """Validate QUACK aux-output support and return fake tensor metadata."""
    if not aux_outputs:
        return ()
    if gemm_op not in QUACK_EPILOGUE_FEATURE_OPS:
        raise NotImplementedError(
            "FlexGEMM generic aux tuple epilogues currently support only "
            f"{QUACK_EPILOGUE_FEATURE_OPS_NAMES}"
        )
    aux_metas = []
    for aux_output in aux_outputs:
        aux_meta = aux_output.meta.get("val")
        if aux_meta is None:
            raise NotImplementedError(
                "FlexGEMM generic aux tuple epilogues require aux output metadata"
            )
        aux_size = ir.convert_shape_to_inductor(aux_meta.shape)
        if not statically_known_shape_equal(aux_size, output_size):
            raise aux_output_shape_error(aux_size, output_size)
        aux_metas.append(aux_meta)
    return tuple(aux_metas)


def allocate_flex_gemm_aux_outs(
    aux_metas: tuple[Any, ...], mat1: TensorBox
) -> tuple[TensorBox, ...]:
    """Allocate auxiliary buffers with their requested dense strides."""
    return tuple(
        empty_strided(
            ir.convert_shape_to_inductor(aux_meta.shape),
            ir.convert_shape_to_inductor(aux_meta.stride()),
            dtype=aux_meta.dtype,
            device=mat1.get_device_or_error(),
        )
        for aux_meta in aux_metas
    )


def flex_gemm_local_reduce_metas(local_reduce) -> tuple[Any, ...]:
    """Return metadata for the optional compressed local-reduce output."""
    if local_reduce is None or local_reduce.store is None:
        return ()
    return (local_reduce.store.node.meta["val"],)


def flex_gemm_quack_configs(
    template_config: FlexGemmEpilogueConfig,
    gemm_input_nodes: list[IRNode],
    epilogue_input_nodes: list[IRNode],
) -> tuple[QuackConfigKey, ...]:
    """Ask QuACK which GemmConfigs this call may pin, default first.

    EpiOps decide epilogue legality; lowering also checks MMA operand layouts.
    The runtime's EpiMod is built from metadata and pruned against GEMM shape hints;
    ``FlexGemmEpilogueCaller.output_node`` guards the shape-dependent rules.
    """
    from torch._inductor.kernel.flex_gemm.runtime import (
        flex_gemm_preferred_config,
        flex_gemm_problem,
        selection_callback,
    )
    from torch._inductor.virtualized import V
    from torch._vendor.quack.cute_dsl_utils import get_device_capacity
    from torch._vendor.quack.gemm_config import cta_tile_shape_m, get_all_configs
    from torch._vendor.quack.gemm_runtime.autotune import legal_mod_configs

    output_transform = template_config.output_transform
    epimod = template_config.epimod(
        selection_callback,
        [node.get_dtype() for node in (*gemm_input_nodes, *epilogue_input_nodes)],
        lambda name: selection_callback,
    )
    sizevars = V.graph.sizevars
    mat1 = gemm_input_nodes[template_config.gemm_op.mat1_index]
    mat2 = gemm_input_nodes[template_config.gemm_op.mat2_index]
    device = mat1.get_device_or_error()
    problem = flex_gemm_problem(
        device,
        sizevars.optimization_hint(mat1.get_size()[-2]),
        sizevars.optimization_hint(mat2.get_size()[-1]),
        None if output_transform is None else output_transform.concat_layout,
        blockscaled=template_config.blockscaled_format is not None,
        varlen_m=template_config.varlen_axis == "m",
        varlen_k=template_config.varlen_axis == "k",
    )
    try:
        legal = legal_mod_configs(
            epimod,
            device,
            problem,
            preferred_config=flex_gemm_preferred_config(problem),
        )
    except ValueError:
        cap = get_device_capacity(device)[0]
        main_store = epimod.output_ops.get("main")
        if (
            isinstance(output_transform, FlexGemmOutputContraction)
            and cap == 9
            and main_store is not None
        ):
            supported = [
                c
                for c in get_all_configs()
                if c.device_capacity == cap and main_store.supports_config(c)
            ]
            if supported and problem.n < (
                min_tile_n := min(c.tile_n for c in supported)
            ):
                raise NotImplementedError(
                    f"FlexGEMM grouped main outputs on SM90 need GEMM N >= {min_tile_n} "
                    f"(the smallest SM90 tile_n), got {problem.n}"
                ) from None
        raise
    if (
        mat1.get_dtype() is torch.float32
        and legal
        and legal[0].device_capacity in (10, 11)
    ):
        a_k_major = statically_known_equal(mat1.get_stride()[-1], 1)
        b_n_major = statically_known_equal(mat2.get_stride()[-1], 1)
        # Two-CTA MMA halves B's N extent per CTA. MN-major TF32 needs whole
        # 32-element SW128_32B atoms per CTA; smaller swizzles can silently produce
        # zeros. K-major TF32 uses K_SW128 (S<3,4,3>, 1024-element period), so
        # slicing the staged smem layout aborts CuTeDSL when cta_n * tile_k > 1024
        # and is not divisible by 1024 (for default tile_k=32: cta_n > 32, % 32 != 0).
        tf32_legal = []
        for c in legal:
            b_mn_major = not a_k_major if c.swap_ab else b_n_major
            cta_m = cta_tile_shape_m(c.tile_m, c.cluster_m, c.device_capacity)
            cta_n = c.tile_n // (c.tile_m // cta_m)
            if cta_n % 32 and (b_mn_major or cta_n > 32):
                continue
            tf32_legal.append(c)
        legal = tuple(tf32_legal)
    return tuple(
        tuple(sorted(dataclasses.asdict(quack_config).items()))
        for quack_config in legal
    )


def flex_gemm_autotune_view_input(node: ir.ReinterpretView) -> torch.Tensor:
    """Rebuild a logical view for Python-backed template benchmarks."""
    from torch._inductor.select_algorithm import (
        AlgorithmSelectorCache,
        get_strides_with_layout_constraints,
    )
    from torch._inductor.virtualized import V

    value = AlgorithmSelectorCache.benchmark_example_value(node)
    base = value if value._base is None else value._base
    sizevars = V.graph.sizevars
    sizes = sizevars.optimization_hints(node.get_size())
    strides = sizevars.optimization_hints(get_strides_with_layout_constraints(node))
    offset = sizevars.optimization_hint(node.get_layout().offset)
    return torch.as_strided(base, sizes, strides, offset)


def lower_quack_flex_gemm(gemm_op, subgraph, args, gemm_kwargs, kernel_options):
    """Lower FlexGEMM through the generated QUACK CuTeDSL template.

    The current pipeline is:

    ::

        FlexGEMM HOP body (FX GraphModule)
                         |
                         v
          find GEMM operands and captured epilogue args
                         |
                         v
             analyze_flex_gemm_epilogue()
                         |
                         +--> output plan + buffer ABI
                         |        `--> derive layout + allocate aux
                         |
                         +--> grouped/reduction geometry
                         |        `--> flex_gemm_quack_configs()
                         |
                         `--> materialize_flex_gemm_epilogue()
                                  `--> CuTeDSL epilogue + callbacks
                         |
                         v
             combine into template choices -> autotune
                         |
                         v
              restore captured output order
    """
    if gemm_op not in FLEX_GEMM_OP_SPECS:
        raise NotImplementedError(
            f"FlexGEMM QUACK backend currently supports only aten.{_SUPPORTED_FLEX_GEMM_OP_NAMES}"
        )
    autotune = kernel_options.get("autotune", False)
    fast_math = kernel_options.get("fast_math", False)
    explicit_config = kernel_options.get("config")
    unsupported_options = OrderedSet(kernel_options) - OrderedSet(
        ["backend", "autotune", "fast_math", "config"]
    )
    if unsupported_options:
        raise NotImplementedError(
            f"unsupported FlexGEMM kernel options: {sorted(unsupported_options)}"
        )
    if not isinstance(fast_math, bool):
        raise NotImplementedError("FlexGEMM fast_math kernel option must be bool")
    if "config" in kernel_options and not isinstance(explicit_config, dict):
        raise NotImplementedError("FlexGEMM config kernel option must be a dict")
    config_constraints = {} if explicit_config is None else dict(explicit_config)
    explicit_swap_ab = config_constraints.get("swap_ab") is True

    from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
        analyze_flex_gemm_epilogue,
        epimod_local_reduce_spec,
        expand_epimod_prepare_softmax_online,
        gemm_node as flex_gemm_node,
        materialize_flex_gemm_epilogue,
    )
    from torch._inductor.kernel.flex_gemm.template import (
        flex_gemm_epilogue_template,
        FlexGemmEpilogueConfig,
        FlexGemmEpilogueLocalReduceConfig,
    )
    from torch._inductor.select_algorithm import autotune_select_algorithm

    op_spec = FLEX_GEMM_OP_SPECS[gemm_op]
    mat1_index = op_spec.mat1_index
    gemm_fx_node = flex_gemm_node(subgraph.graph_module, gemm_op)
    scaled_gemm = gemm_op in FLEX_GEMM_QUACK_ONLY_OPS
    scaled_grouped_mm = gemm_op is torch.ops.aten._scaled_grouped_mm_v2.default
    grouped_mm = scaled_grouped_mm or gemm_op is torch.ops.aten._grouped_mm.default
    placeholders = [
        node for node in subgraph.graph_module.graph.nodes if node.op == "placeholder"
    ]
    placeholder_args = dict(zip(placeholders, args, strict=True))
    blockscaled_format: str | None = None
    varlen_axis: Literal["m", "k"] | None = None
    mainloop_scales: tuple[tuple[torch.fx.Node, str], ...] = ()
    if scaled_gemm:
        if scaled_grouped_mm:
            scaled = quack_scaled_grouped_mm_contract(gemm_fx_node)
            varlen_axis = "m"
        else:
            scaled = quack_blockscaled_contract(gemm_fx_node)
        gemm_operand_nodes = scaled.gemm_inputs
        blockscaled_format = scaled.format
        mainloop_scales = scaled.mainloop_scales
        alpha, beta = 1.0, 0.0
    elif grouped_mm:
        gemm_operand_nodes, varlen_axis = quack_grouped_mm_contract(gemm_fx_node)
        gemm_fx_node.args = gemm_operand_nodes
        alpha, beta = 1.0, 0.0
    else:
        gemm_operand_nodes = gemm_fx_node.args
        unsupported_gemm_kwargs = OrderedSet(gemm_kwargs) - OrderedSet(
            ["alpha", "beta"]
        )
        if unsupported_gemm_kwargs:
            raise NotImplementedError(
                f"unsupported FlexGEMM GEMM kwargs: {sorted(unsupported_gemm_kwargs)}"
            )
        alpha = gemm_fx_node.kwargs.get("alpha", gemm_kwargs.get("alpha", 1.0))
        beta = gemm_fx_node.kwargs.get("beta", gemm_kwargs.get("beta", 1.0))
        if not isinstance(alpha, (int, float)) or not isinstance(beta, (int, float)):
            raise NotImplementedError("FlexGEMM alpha/beta must be static scalars")

    gemm_args: list[TensorBox] = []
    for arg in gemm_operand_nodes:
        gemm_arg = placeholder_args[arg] if isinstance(arg, torch.fx.Node) else arg
        if not isinstance(gemm_arg, TensorBox):
            raise NotImplementedError("FlexGEMM lowering expects tensor GEMM operands")
        gemm_args.append(gemm_arg)
    # QuACK's varlen path reads [0, *offs], the last GEMM operand; build it
    # in-graph so Inductor owns the buffer instead of the runtime allocating
    # during CUDA graph capture.
    if scaled_grouped_mm and blockscaled_format is not None:
        gemm_args[2], gemm_args[-1] = lower_quack_varlen_m_scale_layout(
            gemm_args[2], gemm_args[-1], gemm_args[0]
        )
    elif grouped_mm:
        gemm_args[-1] = constant_pad_nd(gemm_args[-1], [1, 0])
    if varlen_axis == "k":
        # The contract checked FX metadata; pointwise producers would otherwise
        # realize contiguous, turning m-major A into K-major storage. The cast
        # holds because require_stride_order returns a TensorBox for one.
        for index, order in ((0, [0, 1]), (1, [1, 0])):
            gemm_args[index] = cast(
                TensorBox, ir.ExternKernel.require_stride_order(gemm_args[index], order)
            )
    elif scaled_grouped_mm:
        # A pointwise producer followed by a transpose would otherwise realize A
        # M-major.
        gemm_args[0] = require_k_major(gemm_args[0], -1, [1, 0])
        if blockscaled_format is None and is_quack_sm90(gemm_args[1]):
            # Hopper's fp8 MMA reads only K-major B; an in-graph cast would
            # otherwise realize it N-major.
            gemm_args[1] = require_k_major(gemm_args[1], -2, [2, 0, 1])
    mainloop_scale_nodes = tuple(node for node, _ in mainloop_scales)
    mainloop_scale_kinds = tuple(kind for _, kind in mainloop_scales)
    epilogue_arg_placeholders = (
        *mainloop_scale_nodes,
        *flex_gemm_epilogue_arg_placeholders(subgraph.graph_module, gemm_fx_node),
    )
    epilogue_args: list[TensorBox] = []
    for arg in epilogue_arg_placeholders:
        epilogue_arg = placeholder_args[arg]
        if not isinstance(epilogue_arg, TensorBox):
            raise NotImplementedError(
                "FlexGEMM lowering expects tensor epilogue operands"
            )
        epilogue_args.append(epilogue_arg)
    for index, kind in enumerate(mainloop_scale_kinds):
        if kind == "col":
            # Column operands bind as [M, 1], like hoisted column captures.
            epilogue_args[index] = view(
                epilogue_args[index], [*epilogue_args[index].get_size(), 1]
            )
    capture_start = len(mainloop_scale_nodes)
    epilogue_args[capture_start:] = normalize_flex_gemm_1d_captures(
        subgraph.graph_module,
        epilogue_arg_placeholders[capture_start:],
        epilogue_args[capture_start:],
        gemm_fx_node.meta["val"].shape,
    )
    bmm_captures = gemm_op is torch.ops.aten.bmm.default and bool(epilogue_args)
    gemm_input_names = tuple(
        arg.name if isinstance(arg, torch.fx.Node) else f"gemm_arg{index}"
        for index, arg in enumerate(gemm_operand_nodes)
    )
    log_flex_gemm_artifact(
        "problem",
        lambda: format_flex_gemm_problem(
            subgraph.graph_module,
            gemm_op,
            tuple(zip(gemm_input_names, gemm_args, strict=True)),
            tuple(
                zip(
                    (node.name for node in epilogue_arg_placeholders),
                    epilogue_args,
                    strict=True,
                )
            ),
            alpha=float(alpha),
            beta=float(beta),
            autotune=autotune,
            fast_math=fast_math,
            explicit_config=explicit_config,
        ),
        lowering_name=subgraph.name,
    )
    # Normalize supported online-softmax forms before shared analysis.
    expand_epimod_prepare_softmax_online(subgraph.graph_module)
    epilogue_analysis = analyze_flex_gemm_epilogue(subgraph.graph_module, gemm_fx_node)
    log_flex_gemm_artifact(
        "analysis",
        lambda: format_flex_gemm_analysis(epilogue_analysis),
        lowering_name=subgraph.name,
    )
    log_flex_gemm_artifact(
        "analysis_details",
        lambda: format_flex_gemm_analysis_details(epilogue_analysis),
        lowering_name=subgraph.name,
        verbose=True,
    )
    if (
        epilogue_analysis.required_geometries
        and gemm_op not in QUACK_EPILOGUE_FEATURE_OPS
    ):
        raise NotImplementedError(LOCAL_REDUCE_DENSE_MM_SCOPE_ERROR)
    outputs = epilogue_analysis.outputs
    if grouped_mm and outputs.local_reduce is not None:
        # Varlen-M rows never share a group along N, so a stored N-group reduction
        # is per-row and group-safe; M groups would straddle experts. Feed-main is
        # untested under varlen-M (span-1 feed-main also needs the accumulator
        # prepass QuACK rejects with varlen).
        local_reduce = outputs.local_reduce
        store = local_reduce.store
        if (
            varlen_axis != "m"
            or local_reduce.match.geometry.axis != 1
            or local_reduce.feeds_main
            or store is None
            or store.output_layout is not None
        ):
            raise NotImplementedError(
                "FlexGEMM QUACK grouped_mm (varlen) supports grouped reductions only "
                "as stored N-group partials under varlen-M"
            )
        if (
            epimod_local_reduce_spec(epilogue_analysis, local_reduce).prepass
            is not None
        ):
            raise NotImplementedError(
                "FlexGEMM QUACK grouped_mm (varlen) does not support reduction chains "
                "that need QuACK's accumulator prepass"
            )
    output_transform = outputs.output_transform
    if varlen_axis == "k" and output_transform is not None:
        raise NotImplementedError(
            "FlexGEMM varlen-K does not support output contractions or expansions"
        )
    if isinstance(output_transform, FlexGemmOutputContraction) and (
        output_transform.chunked
    ):
        # TODO: Upstream block-scaled concat_layout support to QuACK if needed.
        if blockscaled_format is not None:
            raise NotImplementedError(
                "FlexGEMM block-scaled GEMMs do not yet support chunked output "
                "contractions"
            )
        # Plain fp8 GEMMs can interleave B's columns, but RowWise B scales
        # would need the same permutation.
        if "group_row" in mainloop_scale_kinds:
            raise NotImplementedError(
                "FlexGEMM RowWise GEMMs do not yet support chunked output contractions"
            )
    local_reduce_store = (
        None if outputs.local_reduce is None else outputs.local_reduce.store
    )
    output_meta = outputs.output.meta.get("val")
    if output_meta is None:
        raise NotImplementedError(
            "FlexGEMM generated epilogues require output metadata"
        )
    logical_output_size = ir.convert_shape_to_inductor(output_meta.shape)
    gemm_size = ir.convert_shape_to_inductor(gemm_fx_node.meta["val"].shape)
    # Captures broadcast against the epilogue's lane shape: the GEMM shape when
    # the main output interleaves two lanes, else the (contracted) output shape.
    epilogue_lane_size = (
        gemm_size
        if isinstance(output_transform, FlexGemmOutputExpansion)
        else logical_output_size
    )
    # Auxiliary buffers keep the GEMM shape, including saved chunked pre-activations.
    aux_metas = validate_flex_gemm_aux_outputs(gemm_op, outputs.aux_outputs, gemm_size)
    if (
        isinstance(output_transform, FlexGemmOutputContraction)
        and output_transform.chunked
        and aux_metas
    ):
        alignment = max(16 // aux_metas[0].dtype.itemsize, 1)
        if aux_metas[0].shape[-1] // 2 % alignment:
            raise NotImplementedError(
                "FlexGEMM chunked accumulator auxiliary requires 16-byte aligned halves"
            )
    if varlen_axis == "k":
        for meta in (output_meta, *aux_metas):
            alignment = max(16 // meta.dtype.itemsize, 1)
            if meta.numel() != 0 and any(
                stride % alignment != 0 for stride in meta.stride()[:-1]
            ):
                raise NotImplementedError(
                    "FlexGEMM varlen-K requires 16-byte aligned output strides"
                )
    triton_hint = (
        ""
        if scaled_gemm
        else ", or pass kernel_options={'backend': 'TRITON'} to use the Triton backend"
    )
    if is_windows():
        raise NotImplementedError(
            f"FlexGEMM QUACK backend is not supported on Windows{triton_hint}."
        )
    if not has_flex_gemm_quack():
        raise NotImplementedError(
            "FlexGEMM QUACK backend requires CuTeDSL "
            f"(install `nvidia-cutlass-dsl` and `apache-tvm-ffi`){triton_hint}."
        )
    check_quack_sm90_operands(gemm_args[mat1_index], blockscaled_format is not None)
    check_quack_fp32_operand(gemm_args[mat1_index])
    if config_constraints:
        from torch._vendor.quack.gemm_config import GemmConfig

        config_fields = OrderedSet(
            field.name for field in dataclasses.fields(GemmConfig)
        )
        unknown_fields = OrderedSet(config_constraints) - config_fields
        if unknown_fields:
            raise NotImplementedError(
                f"unknown GemmConfig constraint {sorted(unknown_fields)}; "
                f"choose one of {', '.join(config_fields)}"
            )
    # A terminal ``view(dtype)`` reinterprets bits: the kernel stores the source
    # dtype and the result is re-viewed below.
    output_storage = outputs.output_storage
    output_storage_dtype = (
        output_meta.dtype
        if output_storage is None
        else output_storage.meta["val"].dtype
    )
    if (
        isinstance(output_transform, FlexGemmOutputExpansion)
        and output_transform.chunked
    ):
        alignment = max(16 // output_storage_dtype.itemsize, 1)
        if gemm_fx_node.meta["val"].shape[-1] % alignment:
            raise NotImplementedError(
                "FlexGEMM chunked output expansion requires 16-byte aligned halves"
            )
    packed_uint8_main = (
        isinstance(output_transform, FlexGemmOutputContraction)
        and output_storage_dtype is torch.uint8
    )
    if (
        not output_storage_dtype.is_floating_point
        and output_storage_dtype is not torch.bool
        and not packed_uint8_main
    ):
        raise NotImplementedError(
            "FlexGEMM generic main outputs support only floating-point and bool dtypes"
        )
    local_reduce_metas = flex_gemm_local_reduce_metas(outputs.local_reduce)
    if isinstance(output_transform, FlexGemmOutputContraction):
        # Grouped-main kernel stores use compact N rows through TMA, even
        # when the epilogue returns a strided lane view. Keep outer strides
        # 16-byte aligned when the contracted N extent is not aligned.
        # TODO: Consider relaxing exact output-stride preservation for epilogue
        # views of acc, so bare lane selections can return this compact layout
        # without Inductor adding a layout-restoration copy.
        output_stride = ir.FlexibleLayout.contiguous_strides(logical_output_size)
        output_alignment = max(16 // output_storage_dtype.itemsize, 1)
        output_stride[-2] = (
            ceildiv(logical_output_size[-1], output_alignment) * output_alignment
        )
    else:
        output_stride = ir.convert_shape_to_inductor(output_meta.stride())
    layout = ir.FixedLayout(
        gemm_args[mat1_index].get_device_or_error(),
        output_storage_dtype,
        logical_output_size,
        output_stride,
    )
    mainloop_scale_count = len(mainloop_scale_nodes)
    if bmm_captures and output_transform is not None:
        raise NotImplementedError(
            "FlexGEMM bmm captured tensor reads require a shape-preserving main output"
        )
    validate_flex_gemm_epilogue_views(
        subgraph.graph_module, epilogue_analysis, bmm_captures=bmm_captures
    )
    epilogue_arg_kinds = (
        *mainloop_scale_kinds,
        *infer_flex_gemm_epilogue_arg_kinds(
            gemm_op, epilogue_args[mainloop_scale_count:], epilogue_lane_size
        ),
    )
    if bmm_captures:
        # Batch-shared captures become the 2-D forms QuACK broadcasts over every
        # batch; the runtime then passes rows and columns rank-1.
        epilogue_args = [
            view(arg, arg.get_size()[1:])
            if kind != "tile"
            and len(arg.get_size()) == 3
            and statically_known_equal(arg.get_size()[0], 1)
            else arg
            for arg, kind in zip(epilogue_args, epilogue_arg_kinds, strict=True)
        ]
    gemm_input_nodes = [
        ir.TemplateBuffer.realize_template_input(arg) for arg in gemm_args
    ]
    if blockscaled_format is None:
        for name, index in (("mat1", op_spec.mat1_index), ("mat2", op_spec.mat2_index)):
            operand = gemm_input_nodes[index]
            if ir.is_unaligned(operand):
                raise NotImplementedError(
                    f"FlexGEMM QUACK {name} requires a 16-byte aligned base"
                )
            validate_flex_gemm_matrix_layout(name, operand.get_layout())
        validate_flex_gemm_matrix_layout("output", layout)
        for meta in aux_metas:
            validate_flex_gemm_matrix_layout(
                "auxiliary output",
                ir.FixedLayout(
                    layout.device,
                    meta.dtype,
                    ir.convert_shape_to_inductor(meta.shape),
                    ir.convert_shape_to_inductor(meta.stride()),
                ),
            )
    if isinstance(output_transform, FlexGemmOutputContraction):
        if output_transform.chunked and statically_known_equal(
            gemm_input_nodes[op_spec.mat2_index].get_stride()[-1], 1
        ):
            raise NotImplementedError(
                "FlexGEMM chunked grouped main output requires column-major B storage"
            )
        if "tile" in epilogue_arg_kinds or "interleaved" in epilogue_arg_kinds:
            raise NotImplementedError(
                "FlexGEMM grouped main outputs support only scalar, row, and column "
                "captured tensors"
            )
        # Row captures index logical columns; the kernel reads physical columns,
        # so repeat each value across its lane group (the epilogue reads lane 0).
        require_lane_domain_row_captures(
            epilogue_analysis.local_reduce,
            gemm_fx_node,
            [
                node
                for node, kind in zip(
                    epilogue_arg_placeholders, epilogue_arg_kinds, strict=True
                )
                if kind == "row"
            ],
        )
        epilogue_args = [
            widen_row_capture(arg, output_transform.group) if kind == "row" else arg
            for arg, kind in zip(epilogue_args, epilogue_arg_kinds, strict=True)
        ]
    epilogue_args = require_tma_loadable_tile_captures(
        epilogue_args, epilogue_arg_kinds
    )
    epilogue_input_nodes = [
        ir.TemplateBuffer.realize_template_input(arg) for arg in epilogue_args
    ]
    aux_outs = allocate_flex_gemm_aux_outs(aux_metas, gemm_args[mat1_index])
    local_reduce_outs = allocate_flex_gemm_aux_outs(
        local_reduce_metas, gemm_args[mat1_index]
    )
    aux_input_nodes = [
        ir.TemplateBuffer.realize_template_input(aux_out) for aux_out in aux_outs
    ]
    local_reduce_input_nodes = [
        ir.TemplateBuffer.realize_template_input(local_reduce_out)
        for local_reduce_out in local_reduce_outs
    ]
    input_nodes = [
        *gemm_input_nodes,
        *epilogue_input_nodes,
        *aux_input_nodes,
        *local_reduce_input_nodes,
    ]
    mutated_input_nodes = aux_input_nodes + local_reduce_input_nodes
    aux_out_start = len(gemm_input_nodes) + len(epilogue_input_nodes)
    aux_out_indices = tuple(range(aux_out_start, aux_out_start + len(aux_input_nodes)))
    local_reduce_out_index = (
        aux_out_start + len(aux_input_nodes) if local_reduce_input_nodes else None
    )
    if gemm_args[mat1_index].get_device_or_error().type != "cuda":
        raise NotImplementedError("FlexGEMM QUACK backend requires CUDA tensors")
    epimod_source = materialize_flex_gemm_epilogue(
        subgraph.graph_module,
        epilogue_analysis,
        epilogue_arg_placeholders,
        float(alpha),
        float(beta),
        epilogue_arg_kinds,
        fast_math=fast_math,
        swap_ab=explicit_swap_ab,
        mainloop_scale_count=mainloop_scale_count,
    )
    log_flex_gemm_artifact(
        "lowering_plan",
        lambda: format_flex_gemm_lowering_plan(
            logical_output_size,
            output_meta.dtype,
            tuple(
                zip(
                    (node.name for node in epilogue_arg_placeholders),
                    epilogue_arg_kinds,
                    strict=True,
                )
            ),
            aux_metas,
            local_reduce_metas,
            local_reduce_layout=(
                None if local_reduce_store is None else local_reduce_store.output_layout
            ),
        ),
        lowering_name=subgraph.name,
    )
    log_flex_gemm_artifact(
        "generated_epilogue",
        lambda: epimod_source.source.strip(),
        lowering_name=subgraph.name,
        verbose=True,
    )
    template_local_reduce = FlexGemmEpilogueLocalReduceConfig.from_plan(
        outputs.local_reduce, local_reduce_out_index, epimod_source
    )
    if epimod_source.local_reduce_fragment_reduced:
        # Fragment partials are lowered for the unswapped accumulator geometry.
        config_constraints["swap_ab"] = False
    epilogue_arg_indices = tuple(
        range(
            len(gemm_input_nodes),
            len(gemm_input_nodes) + len(epilogue_input_nodes),
        )
    )
    template_config = FlexGemmEpilogueConfig(
        epilogue_name=epimod_source.name,
        epilogue_source=epimod_source.source,
        gemm_op=op_spec,
        alpha=float(alpha),
        beta=float(beta),
        blockscaled_format=blockscaled_format,
        quack_config=None,
        varlen_axis=varlen_axis,
        epilogue_arg_indices=epilogue_arg_indices,
        epilogue_arg_kinds=epilogue_arg_kinds,
        aux_out_indices=aux_out_indices,
        local_reduce=template_local_reduce,
        output_transform=output_transform,
    )
    template_kwargs = dict(
        input_nodes=input_nodes,
        layout=layout,
        mutated_inputs=mutated_input_nodes or None,
    )
    legal_configs = flex_gemm_quack_configs(
        template_config, gemm_input_nodes, epilogue_input_nodes
    )
    if config_constraints:
        legal_configs = tuple(
            config
            for config in legal_configs
            if all(
                type(field) is type(value) and field == value
                for name, value in config_constraints.items()
                for field in (dict(config)[name],)
            )
        )
        if not legal_configs:
            raise NotImplementedError(
                "no supported GemmConfig matches "
                f"config_constraints={config_constraints!r} for this call"
            )
    from torch._inductor.virtualized import V

    sizevars = V.graph.sizevars
    mat1, mat2 = (gemm_input_nodes[i] for i in (op_spec.mat1_index, op_spec.mat2_index))
    m_hint = sizevars.optimization_hint(mat1.get_size()[-2])
    n_hint = sizevars.optimization_hint(mat2.get_size()[-1])
    # Block-scaled calls keep QuACK's shape-aware blockscaled default; the
    # varlen-M order was measured on bf16/fp16 grouped_mm, and plain fp8
    # varlen-M autotunes over it from its own measured default.
    dense_shape = None if blockscaled_format is not None else (m_hint, n_hint)
    ranked_varlen = varlen_axis == "m" and blockscaled_format is None
    if autotune:
        quack_configs = flex_gemm_search_space(
            legal_configs,
            varlen=ranked_varlen,
            dense_shape=dense_shape if gemm_op is torch.ops.aten.mm.default else None,
        )
    else:
        default = flex_gemm_default_config(
            legal_configs,
            varlen=ranked_varlen,
            fp8=scaled_gemm and blockscaled_format is None,
            dense_shape=dense_shape,
        )
        quack_configs = (default,)
    log_flex_gemm_artifact(
        "config_candidates",
        lambda: format_flex_gemm_config_candidates(quack_configs, autotune=autotune),
        lowering_name=subgraph.name,
    )
    choices: list[Any] = []
    for quack_config in quack_configs:
        error = flex_gemm_epilogue_template.maybe_append_choice(
            choices,
            config=dataclasses.replace(template_config, quack_config=quack_config),
            **template_kwargs,
        )
        if error is not None:
            raise error
    input_gen_fns = {
        index: flex_gemm_autotune_view_input
        for index, input_node in enumerate(input_nodes)
        if isinstance(input_node, ir.ReinterpretView)
    }
    if grouped_mm:
        input_gen_fns[template_config.cu_seqlens_index] = functools.partial(
            flex_gemm_cu_seqlens_benchmark_input,
            total_length=mat1.get_size()[-1]
            if varlen_axis == "k"
            else logical_output_size[0],
        )
    result, _ = autotune_select_algorithm(
        "flex_gemm_epilogue",
        choices,
        input_nodes,
        layout,
        input_gen_fns=input_gen_fns or None,
        **({"return_multi_template": False} if mutated_input_nodes else {}),
    )
    if autotune and len(choices) == 1:
        # autotune_select_algorithm skips a lone candidate; compile it now so
        # autotune=True never defers compilation to the first call. Other calls keep
        # lazy first-call compilation and allocate no example tensors.
        choices[0].precompile(use_workers=False)
    structural_outs = {}
    if local_reduce_store is not None:
        structural_outs[local_reduce_store.node] = local_reduce_outs[0]
    aux_iter = iter(aux_outs)
    ordered_aux_outs = [
        structural_outs[node] if node in structural_outs else next(aux_iter)
        for node in outputs.returned_aux_outputs
    ]
    if output_storage_dtype is not output_meta.dtype:
        result = TensorBox(ir.DtypeView.create(result, output_meta.dtype))
    return (result, *ordered_aux_outs)


@register_lowering(flex_gemm_hop, type_promotion_kind=None)
def flex_gemm_lowering(gemm_op, subgraph, args, gemm_kwargs, kernel_options):
    """Dispatch FlexGEMM to ordinary Inductor lowering or the QUACK template."""
    body_gemm_op = flex_gemm_body_gemm_op(gemm_op, gemm_kwargs)
    backend = resolve_flex_gemm_backend(body_gemm_op, args, kernel_options)
    if body_gemm_op in FLEX_GEMM_QUACK_ONLY_OPS and backend != "QUACK":
        api_name = FLEX_GEMM_OP_SPECS[body_gemm_op].name
        raise NotImplementedError(f"FlexGEMM F.{api_name} requires backend='QUACK'")
    if backend == "NVGEMM" and gemm_op in FLEX_GEMM_OP_SPECS:
        mat1 = args[FLEX_GEMM_OP_SPECS[gemm_op].mat1_index]
        if isinstance(mat1, TensorBox) and is_bf16x9_matmul(
            mat1.get_device_or_error().type, mat1.get_dtype()
        ):
            # See Note [BF16x9 precision] in torch/_inductor/utils.py.
            warning_once(
                log,
                "FlexGEMM NVGEMM does not support bfx9 precision; using ATen/cuBLAS instead.",
            )
            return process_subgraph_nodes(subgraph.graph_module, list(args))
    if backend == "NVGEMM":
        unsupported_options = OrderedSet(kernel_options) - OrderedSet(
            ("backend", "autotune")
        )
        if unsupported_options:
            raise NotImplementedError(
                f"Unsupported NVGEMM FlexGEMM options: {unsupported_options}"
            )
        autotune = kernel_options.get("autotune", False)
        if not isinstance(autotune, bool):
            raise NotImplementedError("NVGEMM FlexGEMM autotune must be a bool")
        decompose_nvgemm_additive_gemm(subgraph.graph_module)
        # NVGEMM templates require max_autotune. autotune=False caps each heuristic
        # family at one config; supplemental wide-tile EFC choices may remain.
        nvgemm_config: dict[str, Any] = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "NVGEMM",
            "nvgemm_max_profiling_configs": 1,
        }
        if autotune:
            nvgemm_config.update(
                nvgemm_max_profiling_configs=None,
                nvgemm_supplement_configs=True,
                nvgemm_swap_ab=True,
            )
        with config.patch(nvgemm_config):
            return process_subgraph_nodes(subgraph.graph_module, list(args))
    if backend == "QUACK":
        return lower_quack_flex_gemm(
            body_gemm_op, subgraph, args, gemm_kwargs, kernel_options
        )
    return process_subgraph_nodes(subgraph.graph_module, list(args))
