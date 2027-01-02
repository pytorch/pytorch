# mypy: allow-untyped-defs
import dataclasses
import sys
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from functools import partial
from typing import Any, cast

import torch
import torch.utils._pytree as pytree
from torch._C import DispatchKey
from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise
from torch._higher_order_ops.utils import (
    potential_input_alias_or_mutation,
    reenter_make_fx,
    register_fake,
    unique_graph_id,
)
from torch._ops import HigherOrderOperator
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch._prims_common.wrappers import elementwise_type_promotion_wrapper
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.proxy_tensor import (
    _DecompositionTable,
    ProxyTorchDispatchMode,
    track_tensor_tree,
)


@dataclasses.dataclass(frozen=True)
class FlexGemmOpSpec:
    """Canonical operand positions for a supported FlexGEMM op."""

    name: str
    mat1_index: int
    mat2_index: int
    bias_index: int | None = None


FLEX_GEMM_OP_SPECS = {
    torch.ops.aten.mm.default: FlexGemmOpSpec("mm", 0, 1),
    torch.ops.aten.addmm.default: FlexGemmOpSpec("addmm", 1, 2, bias_index=0),
    torch.ops.aten.bmm.default: FlexGemmOpSpec("bmm", 0, 1),
    torch.ops.aten.baddbmm.default: FlexGemmOpSpec("baddbmm", 1, 2, bias_index=0),
    torch.ops.aten._scaled_mm_v2.default: FlexGemmOpSpec("scaled_mm", 0, 1),
    torch.ops.aten._grouped_mm.default: FlexGemmOpSpec("grouped_mm", 0, 1),
    torch.ops.aten._scaled_grouped_mm_v2.default: FlexGemmOpSpec(
        "scaled_grouped_mm", 0, 1
    ),
}
FLEX_GEMM_OP_ALIASES = {
    torch.mm: torch.ops.aten.mm.default,
    torch.addmm: torch.ops.aten.addmm.default,
    torch.bmm: torch.ops.aten.bmm.default,
    torch.baddbmm: torch.ops.aten.baddbmm.default,
    torch.nn.functional.grouped_mm: torch.ops.aten._grouped_mm.default,
    torch._grouped_mm: torch.ops.aten._grouped_mm.default,
}
_SUPPORTED_BACKENDS = {"AUTO", "NVGEMM", "QUACK", "TRITON"}


def _is_windows() -> bool:
    return sys.platform == "win32"


def resolve_flex_gemm_backend(
    body_gemm_op: torch._ops.OpOverload,
    args: Sequence[Any],
    kernel_options: Mapping[str, Any],
) -> str:
    """Resolve ``"AUTO"`` to ``"QUACK"`` or ``"TRITON"``, leaving explicit backends unchanged."""
    backend = kernel_options.get("backend", "TRITON")
    if backend != "AUTO":
        return backend
    if body_gemm_op in FLEX_GEMM_QUACK_ONLY_OPS:
        return "QUACK"
    spec = FLEX_GEMM_OP_SPECS.get(body_gemm_op)
    mat1 = (
        args[spec.mat1_index]
        if spec is not None and spec.mat1_index < len(args)
        else None
    )
    device = (
        mat1.device
        if isinstance(mat1, torch.Tensor)
        else mat1.get_device_or_error()
        if hasattr(mat1, "get_device_or_error")
        else None
    )
    if (
        device is None
        or _is_windows()
        or torch.version.hip is not None
        or device.type != "cuda"
        or not torch.cuda.is_available()
    ):
        return "TRITON"
    try:
        major = torch.cuda.get_device_capability(device)[0]
    except AssertionError:
        return "TRITON"
    return "QUACK" if major >= 9 else "TRITON"


_SUPPORTED_FLEX_GEMM_OP_NAMES = "/".join(
    spec.name for spec in FLEX_GEMM_OP_SPECS.values()
)
_PRESERVE_FLEX_GEMM_GEMM_OP = "preserve_flex_gemm_gemm_op"

# Note [Preserving FlexGEMM body GEMMs]
# FlexGEMM lowering materializes the captured epilogue by finding the body GEMM
# node whose target matches the HOP-carried gemm_op. Generic graph passes must
# not replace that node with a different GEMM plus wrappers or padded operands.
# This body pass tags the node so joint- and post-grad rewrites keep the captured
# GEMM contract intact until FlexGEMM lowering owns the graph.


def mark_flex_gemm_body_gemm_node(
    body_graph: torch.fx.GraphModule, gemm_op: torch._ops.OpOverload
) -> None:
    """Mark body GEMMs so Inductor's batch-1 bmm rewrite keeps them matchable."""
    for node in body_graph.graph.find_nodes(op="call_function", target=gemm_op):
        node.meta[_PRESERVE_FLEX_GEMM_GEMM_OP] = True


FLEX_GEMM_BODY_GRAPH_PASSES: tuple[
    Callable[[torch.fx.GraphModule, torch._ops.OpOverload], None], ...
] = (mark_flex_gemm_body_gemm_node,)


@elementwise_type_promotion_wrapper(
    type_promoting_args=("x",),
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
)
def flex_gemm_fast_math_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Use the tanh sigmoid identity selected by QUACK fast math."""
    return torch.tanh(x * 0.5) * 0.5 + 0.5


@elementwise_type_promotion_wrapper(
    type_promoting_args=("x",),
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
)
def flex_gemm_fast_math_silu(x: torch.Tensor) -> torch.Tensor:
    """Use the tanh SiLU identity selected by QUACK fast math."""
    half = x * 0.5
    return half * torch.tanh(half) + half


def flex_gemm_fast_math_gelu(
    x: torch.Tensor,
    approximate: str = "none",
    *,
    fallback: Callable[..., Any],
) -> torch.Tensor:
    """Select the standard tanh GELU approximation for exact GELU calls."""
    if approximate == "none":
        approximate = "tanh"
    return fallback(x, approximate)


FLEX_GEMM_FAST_MATH_DECOMPOSITIONS: dict[torch._ops.OpOverload, Callable[..., Any]] = {
    torch.ops.aten.sigmoid.default: flex_gemm_fast_math_sigmoid,
    torch.ops.aten.silu.default: flex_gemm_fast_math_silu,
}


def flex_gemm_body_decomposition_table(
    kernel_options: dict[str, Any],
    decomposition_table: _DecompositionTable,
) -> dict[torch._ops.OperatorBase, Callable[..., Any]] | None:
    """Override composite body decompositions enabled by QUACK fast math."""
    if (
        kernel_options.get("backend") != "QUACK"
        or kernel_options.get("fast_math") is not True
    ):
        return None
    merged_decompositions: dict[torch._ops.OperatorBase, Callable[..., Any]] = dict(
        cast(
            "Mapping[torch._ops.OperatorBase, Callable[..., Any]]",
            decomposition_table,
        )
    )
    merged_decompositions.update(FLEX_GEMM_FAST_MATH_DECOMPOSITIONS.items())
    gelu = torch.ops.aten.gelu.default
    if gelu in merged_decompositions:
        merged_decompositions[gelu] = partial(
            flex_gemm_fast_math_gelu, fallback=merged_decompositions[gelu]
        )
    return merged_decompositions


def nvfp4_pack(input: torch.Tensor) -> torch.Tensor:
    """Pack adjacent Float32 values into E2M1x2 storage for FlexGEMM tests.

    This private helper lets tests spell the intended epilogue with public inline
    assembly while a blessed user-facing quantization API is still being decided.
    The last dimension is one low/high pair: the PTX x2 conversion consumes both
    values and emits one byte, whose same-width dtype view supplies the logical
    ``torch.float4_e2m1fn_x2`` type without changing storage.
    """
    if input.dtype is not torch.float32 or input.ndim == 0 or input.shape[-1] != 2:
        raise ValueError(
            "NVFP4 pack input must be Float32 with innermost dimension 2, "
            f"got dtype={input.dtype}, shape={tuple(input.shape)}"
        )
    if torch.compiler.is_compiling() or is_fake(input):
        low = input[..., 0]
        high = input[..., 1]
        packed = inline_asm_elementwise(
            high,
            low,
            asm_str=(
                "{ .reg .b8 packed; "
                "cvt.rn.satfinite.e2m1x2.f32 packed, $1, $2; "
                "cvt.u32.u8 $0, packed; }"
            ),
            constraints="=r,r,r",
            dtype=torch.uint8,
        )
        return packed.contiguous().view(torch.float4_e2m1fn_x2)

    # Eager path is mostly for testing.
    input_bits = input.view(torch.int32)
    sign = input_bits & 0x80000000
    magnitude = (input_bits ^ sign).view(torch.float32)
    saturated = magnitude >= 6.0
    denormal = (~saturated) & (magnitude < 1.0)
    normal = ~(saturated | denormal)
    denormal_code = ((magnitude + 4194304.0).view(torch.int32) - 1249902592).to(
        torch.uint8
    )
    normal_bits = magnitude.view(torch.int32)
    mantissa_odd = (normal_bits >> 22) & 1
    normal_code = ((normal_bits - 1054867457 + mantissa_odd) >> 22).to(torch.uint8)
    codes = torch.full_like(magnitude, 7, dtype=torch.uint8)
    codes = torch.where(denormal, denormal_code, codes)
    codes = torch.where(normal, normal_code, codes)
    codes = codes | (((sign >> 28).to(torch.uint8)) & 8)
    packed = (codes[..., 1] << 4) | codes[..., 0]
    return packed.contiguous().view(torch.float4_e2m1fn_x2)


@torch.library.custom_op("flex_gemm::to_blocked", mutates_args=())
def to_blocked(input_matrix: torch.Tensor) -> torch.Tensor:
    """Rearrange a scale matrix into the cuBLAS 128x4 blocked format.

    Args:
        input_matrix: Two-dimensional matrix of block-scaling factors.

    Returns:
        Flattened blocked storage, including zero-filled padding tiles.
    """
    if input_matrix.ndim != 2:
        raise ValueError(f"to_blocked expects a 2-D tensor, got {input_matrix.ndim}-D")
    rows, cols = input_matrix.shape
    if rows == 0 or cols == 0:
        return input_matrix.new_empty(0)
    row_blocks = (rows + 127) // 128
    col_blocks = (cols + 3) // 4
    padded_rows = row_blocks * 128
    padded_cols = col_blocks * 4
    padded = input_matrix
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(
            (padded_rows, padded_cols),
            device=input_matrix.device,
            dtype=input_matrix.dtype,
        )
        padded[:rows, :cols] = input_matrix
    blocks = padded.reshape(row_blocks, 128, col_blocks, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)


@to_blocked.register_fake
def _(input_matrix: torch.Tensor) -> torch.Tensor:
    if input_matrix.ndim != 2:
        raise ValueError(f"to_blocked expects a 2-D tensor, got {input_matrix.ndim}-D")
    rows, cols = input_matrix.shape
    return torch.empty(
        512 * ((rows + 127) // 128) * ((cols + 3) // 4),
        device=input_matrix.device,
        dtype=input_matrix.dtype,
    )


def check_flex_gemm_alias_and_mutation(
    body_fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    pre_dispatch: bool,
) -> None:
    """Allow aliased inputs while rejecting output aliases and mutation."""
    (_, input_output_aliases, output_aliases), mutations = (
        potential_input_alias_or_mutation(body_fn, inputs, pre_dispatch)
    )
    if input_output_aliases or output_aliases:
        raise RuntimeError("flex_gemm might be aliasing an input and output")
    if mutations:
        raise RuntimeError("flex_gemm might be modifying an input")


# NOTE [FlexGEMM scaled-mm surrogate]
# ProxyTensor cannot carry an OpOverload whose schema requires exact strides as
# a HOP input. The HOP therefore carries a stride-neutral op (aten.mm for
# aten._scaled_mm_v2, aten._grouped_mm for aten._scaled_grouped_mm_v2) while its
# body contains the scaled op; static kwargs identify the body op for analysis.
# TODO: Remove this surrogate and its decoder once the scaled ops'
# needs_exact_strides tags are replaced with lowering-time layout constraints;
# pass the scaled ops directly to the HOP instead.
FLEX_GEMM_SURROGATE_BODY_OPS = {
    "scaled_mm": (torch.ops.aten.mm.default, torch.ops.aten._scaled_mm_v2.default),
    "scaled_grouped_mm": (
        torch.ops.aten._grouped_mm.default,
        torch.ops.aten._scaled_grouped_mm_v2.default,
    ),
}
# Scaled bodies have no unfused Inductor fallback; they always lower via QUACK.
FLEX_GEMM_QUACK_ONLY_OPS = frozenset(
    body_op for _, body_op in FLEX_GEMM_SURROGATE_BODY_OPS.values()
)


def flex_gemm_body_gemm_op(
    gemm_op: torch._ops.OpOverload, gemm_kwargs: dict[str, Any]
) -> torch._ops.OpOverload:
    """Return the GEMM op captured inside the FlexGEMM body graph."""
    surrogate = FLEX_GEMM_SURROGATE_BODY_OPS.get(gemm_kwargs.get("flex_gemm_op", ""))
    return gemm_op if surrogate is None else surrogate[1]


def apply_flex_gemm_body_graph_passes(
    body_graph: torch.fx.GraphModule, gemm_op: torch._ops.OpOverload
) -> None:
    """Apply FlexGEMM body annotations before generic Inductor graph passes."""
    for graph_pass in FLEX_GEMM_BODY_GRAPH_PASSES:
        graph_pass(body_graph, gemm_op)


class FlexGemm(HigherOrderOperator):
    def __init__(self) -> None:
        super().__init__("flex_gemm")

    def __call__(
        self,
        gemm_op: torch._ops.OpOverload,
        body_fn: Callable[..., Any],
        gemm_args: tuple[Any, ...],
        gemm_kwargs: dict[str, Any],
        kernel_options: dict[str, Any],
    ) -> Any:
        if gemm_op not in FLEX_GEMM_OP_SPECS:
            raise RuntimeError(f"unsupported GEMM op for FlexGEMM: {gemm_op}")
        if not isinstance(gemm_args, (tuple, list)):
            raise RuntimeError(f"gemm_args must be a tuple/list, got {type(gemm_args)}")
        gemm_args = tuple(gemm_args)
        if not all(
            isinstance(
                arg,
                (
                    torch.Tensor,
                    torch.SymInt,
                    torch.SymFloat,
                    torch.SymBool,
                    int,
                    float,
                    bool,
                ),
            )
            for arg in gemm_args
        ):
            raise RuntimeError(
                "gemm_args must be a tuple of tensors, SymInts, SymFloats, "
                f"SymBools, ints, floats, or bools, got {gemm_args}"
            )
        if not isinstance(gemm_kwargs, dict):
            raise RuntimeError(f"gemm_kwargs must be a dict, got {type(gemm_kwargs)}")
        if any(
            isinstance(value, torch.Tensor) for value in pytree.tree_leaves(gemm_kwargs)
        ):
            raise RuntimeError(
                "gemm_kwargs must not contain tensor values; pass tensor inputs through gemm_args"
            )
        if not isinstance(kernel_options, dict):
            raise RuntimeError(
                f"kernel_options must be a dict, got {type(kernel_options)}"
            )

        kernel_options = dict(kernel_options)
        kernel_options.setdefault("backend", "TRITON")
        backend = kernel_options["backend"]
        if backend not in _SUPPORTED_BACKENDS:
            raise RuntimeError(
                f"unsupported FlexGEMM backend: {backend}; "
                f"expected one of {sorted(_SUPPORTED_BACKENDS)}"
            )
        return super().__call__(
            gemm_op, body_fn, gemm_args, gemm_kwargs, kernel_options
        )


flex_gemm_hop = FlexGemm()


def scaled_mm_arg_list(value: Any, name: str) -> tuple[torch.Tensor, ...]:
    """Normalize one public scaled-mm tensor or tensor-list argument."""
    values = tuple(value) if isinstance(value, list) else (value,)
    if not values or not all(isinstance(item, torch.Tensor) for item in values):
        raise RuntimeError(f"{name} must be a tensor or non-empty list of tensors")
    return values


def scaled_mm_enum_values(
    value: Any, name: str, enum_type: type[Enum]
) -> tuple[int, ...]:
    """Normalize one public scaled-mm enum or enum-list argument."""
    values = tuple(value) if isinstance(value, list) else (value,)
    if not values:
        raise RuntimeError(f"{name} must not be empty")
    if not all(isinstance(item, enum_type) for item in values):
        raise RuntimeError(f"{name} must contain {enum_type.__name__} values")
    return tuple(item.value for item in values)


_BLOCKWISE_1X16 = torch.nn.functional.ScalingType.BlockWise1x16.value
_BLOCKWISE_1X32 = torch.nn.functional.ScalingType.BlockWise1x32.value
_TENSORWISE = torch.nn.functional.ScalingType.TensorWise.value
_ROWWISE = torch.nn.functional.ScalingType.RowWise.value
_MXFP8_GROUPED_SCALE_SHAPE_ERROR = (
    "FlexGEMM MXFP8 scaled grouped GEMMs require a 2-D scale_a with at least "
    "total_M rows and scale_b of shape "
    "(num_groups, round_up(N, 128) * round_up(K // 32, 4))"
)
_SWIZZLE_32_4_4 = torch.nn.functional.SwizzleType.SWIZZLE_32_4_4.value
_NO_SWIZZLE = torch.nn.functional.SwizzleType.NO_SWIZZLE.value
# Per-operand scale recipe -> (QuACK format, required swizzles, data dtype,
# block-scale dtype). Both operands must use the same entry.
QUACK_BLOCKSCALED_RECIPES: dict[
    tuple[int, ...], tuple[str, tuple[int, ...], torch.dtype, torch.dtype]
] = {
    (_BLOCKWISE_1X32,): (
        "mxfp8_e4m3",
        (_SWIZZLE_32_4_4,),
        torch.float8_e4m3fn,
        torch.float8_e8m0fnu,
    ),
    (_BLOCKWISE_1X16,): (
        "nvfp4",
        (_SWIZZLE_32_4_4,),
        torch.float4_e2m1fn_x2,
        torch.float8_e4m3fn,
    ),
    (_BLOCKWISE_1X16, _TENSORWISE): (
        "nvfp4",
        (_SWIZZLE_32_4_4, _NO_SWIZZLE),
        torch.float4_e2m1fn_x2,
        torch.float8_e4m3fn,
    ),
}


def validate_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: Sequence[torch.Tensor],
    scale_b: Sequence[torch.Tensor],
    recipe_a: Sequence[int],
    recipe_b: Sequence[int],
    swizzle_a: Sequence[int],
    swizzle_b: Sequence[int],
    op_name: str = "scaled-mm",
) -> str:
    """Validate the fused scaled-mm operands and return their shared QuACK format."""
    recipe = tuple(recipe_a)
    contract = QUACK_BLOCKSCALED_RECIPES.get(recipe)
    if contract is None or tuple(recipe_b) != recipe:
        raise NotImplementedError(
            f"FlexGEMM {op_name} requires matching BlockWise1x32 MXFP8 or "
            "BlockWise1x16 NVFP4 recipes, with optional NVFP4 TensorWise global scales"
        )
    format_name, swizzles, data_dtype, scale_dtype = contract
    if (
        tuple(swizzle_a) != swizzles
        or tuple(swizzle_b) != swizzles
        or len(scale_a) != len(recipe)
        or len(scale_b) != len(recipe)
    ):
        raise NotImplementedError(
            f"FlexGEMM {op_name} requires one SWIZZLE_32_4_4 block scale per operand "
            "and optional unswizzled NVFP4 TensorWise scales"
        )
    if (mat_a.dtype, mat_b.dtype, scale_a[0].dtype, scale_b[0].dtype) != (
        data_dtype,
        data_dtype,
        scale_dtype,
        scale_dtype,
    ):
        raise NotImplementedError(
            f"FlexGEMM {format_name} {op_name} requires "
            f"{data_dtype} data and {scale_dtype} scales"
        )
    for scale in (*scale_a[1:], *scale_b[1:]):
        if scale.dtype is not torch.float32 or tuple(scale.shape) not in (
            (),
            (1,),
            (1, 1),
        ):
            raise NotImplementedError(
                "FlexGEMM NVFP4 TensorWise scales must be scalar Float32 tensors"
            )
    return format_name


def validate_scaled_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: Sequence[torch.Tensor],
    scale_b: Sequence[torch.Tensor],
    recipe_a: Sequence[int],
    recipe_b: Sequence[int],
    swizzle_a: Sequence[int],
    swizzle_b: Sequence[int],
    offs: torch.Tensor | None,
    output_dtype: torch.dtype | None,
) -> str | None:
    """Validate the fused variable-length-M scaled grouped operands.

    Returns the QuACK block-scaled format for MXFP8, or None for TensorWise and
    RowWise. Those scales are constant along K, so they factor out of each dot
    product: lowering runs QuACK's plain fp8 GEMM and multiplies the fp32
    accumulator by them before ``epilogue_fn``.

    MXFP8 scales use the public per-group SWIZZLE_32_4_4 layout of
    ``F.scaled_grouped_mm``: 2-D A scales concatenate each group's blocked
    scales (rows padded to 128) in offset order; 3-D B scales are
    ``(groups, blocked_N * blocked_K)``. A TensorWise scale holds one value
    shared by all groups or one value per group; RowWise scales are
    ``[total_M]`` for A and ``[groups, N]`` for B.
    """
    recipe = tuple(recipe_a)
    if recipe != tuple(recipe_b) or recipe not in (
        (_BLOCKWISE_1X32,),
        (_TENSORWISE,),
        (_ROWWISE,),
    ):
        raise NotImplementedError(
            "FlexGEMM scaled grouped GEMMs support only matching BlockWise1x32 "
            "MXFP8, TensorWise, or RowWise recipes"
        )
    if mat_a.ndim != 2 or mat_b.ndim != 3:
        raise NotImplementedError(
            "FlexGEMM scaled grouped GEMMs support only variable-length M "
            "(2-D mat_a, 3-D mat_b)"
        )
    # The _scaled_grouped_mm_v2 meta checks shapes, alignment, and offs dtype.
    groups, k, n = mat_b.shape
    if k == 0:
        # QuACK zero-fills the accumulator only for varlen-K.
        raise NotImplementedError("FlexGEMM scaled grouped GEMMs require K > 0")
    if not isinstance(offs, torch.Tensor) or offs.shape != (groups,):
        raise NotImplementedError(
            "FlexGEMM scaled grouped GEMMs require an offs tensor with one end "
            "offset per mat_b group"
        )
    if recipe != (_BLOCKWISE_1X32,):
        validate_fp8_accumulator_scales(
            mat_a, mat_b, scale_a, scale_b, recipe, swizzle_a, swizzle_b, output_dtype
        )
        return None
    format_name = validate_scaled_mm(
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        recipe_a,
        recipe_b,
        swizzle_a,
        swizzle_b,
        op_name="scaled grouped GEMM",
    )
    if k % 32:
        # The documented round_up(K // 32, 4) scale columns cover only whole blocks.
        raise ValueError(
            f"FlexGEMM MXFP8 scaled grouped GEMMs require K divisible by 32, got K={k}"
        )
    # Eager MSLK's scale shape checks, which the meta leaves to the kernel.
    # Each size comparison is its own torch._check_value, so comparisons on
    # unbacked sizes become runtime asserts; Dynamo needs a constant message.
    (a_scale,), (b_scale,) = scale_a, scale_b
    torch._check_value(
        a_scale.ndim == 2 and b_scale.ndim == 2,
        lambda: _MXFP8_GROUPED_SCALE_SHAPE_ERROR,
    )
    blocked_size = (n + 127) // 128 * 128 * ((k // 32 + 3) // 4 * 4)
    for passed in (
        a_scale.size(0) >= mat_a.size(0),
        b_scale.size(0) == groups,
        b_scale.size(1) == blocked_size,
    ):
        torch._check_value(passed, lambda: _MXFP8_GROUPED_SCALE_SHAPE_ERROR)
    if output_dtype not in (None, torch.bfloat16):
        raise NotImplementedError(
            "FlexGEMM MXFP8 scaled grouped GEMMs require output_dtype=torch.bfloat16"
        )
    return format_name


def validate_fp8_accumulator_scales(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: Sequence[torch.Tensor],
    scale_b: Sequence[torch.Tensor],
    recipe: tuple[int, ...],
    swizzle_a: Sequence[int],
    swizzle_b: Sequence[int],
    output_dtype: torch.dtype | None,
) -> None:
    """Validate varlen-M TensorWise or RowWise scales, which apply to the accumulator.

    Narrows the eager ``F.scaled_grouped_mm`` contract: both inputs must be
    ``float8_e4m3fn`` (QuACK needs matching A/B dtypes), and swizzles must be
    omitted or ``NO_SWIZZLE`` rather than ignored. Unlike eager, scale strides
    are not checked; lowering copies scales QuACK cannot read in place.
    """
    name = "TensorWise" if recipe == (_TENSORWISE,) else "RowWise"
    if mat_a.dtype != torch.float8_e4m3fn or mat_b.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"FlexGEMM {name} scaled grouped GEMMs require float8_e4m3fn inputs"
        )
    if (
        len(scale_a) != 1
        or len(scale_b) != 1
        or scale_a[0].dtype != torch.float32
        or scale_b[0].dtype != torch.float32
        or tuple(swizzle_a) not in ((), (_NO_SWIZZLE,))
        or tuple(swizzle_b) not in ((), (_NO_SWIZZLE,))
    ):
        raise NotImplementedError(
            f"FlexGEMM {name} scaled grouped GEMMs require one unswizzled float32 "
            "scale per operand"
        )
    groups, n = mat_b.shape[0], mat_b.shape[2]
    if recipe == (_TENSORWISE,):
        if output_dtype not in (None, torch.bfloat16, torch.float16, torch.float32):
            raise NotImplementedError(
                "FlexGEMM TensorWise scaled grouped GEMMs support bfloat16, "
                "float16, and float32 outputs"
            )
        if not all(
            scale.numel() == 1 or scale.shape == (groups,)
            for scale in (scale_a[0], scale_b[0])
        ):
            raise NotImplementedError(
                "FlexGEMM TensorWise scales must hold one value or one value per group"
            )
        return
    if output_dtype not in (None, torch.bfloat16):
        raise NotImplementedError(
            "FlexGEMM RowWise scaled grouped GEMMs require output_dtype=torch.bfloat16"
        )
    if scale_a[0].shape != (mat_a.shape[0],) or scale_b[0].shape != (groups, n):
        raise NotImplementedError(
            "FlexGEMM RowWise scaled grouped GEMMs require [total_M] A scales "
            "and [groups, N] B scales"
        )


@dataclasses.dataclass(frozen=True)
class ScaledGemmCall:
    """A public scaled GEMM call normalized to aten v2 list arguments."""

    mat_a: torch.Tensor
    mat_b: torch.Tensor
    scale_a: tuple[torch.Tensor, ...]
    scale_b: tuple[torch.Tensor, ...]
    recipe_a: tuple[int, ...]
    recipe_b: tuple[int, ...]
    swizzle_a: tuple[int, ...]
    swizzle_b: tuple[int, ...]
    output_dtype: torch.dtype | None


def normalize_scaled_gemm_call(
    api_name: str,
    gemm_args: tuple[Any, ...],
    gemm_kwargs: dict[str, Any],
    kernel_options: dict[str, Any],
) -> tuple[ScaledGemmCall, dict[str, Any]]:
    """Normalize arguments shared by F.scaled_mm and F.scaled_grouped_mm.

    Returns the normalized call and the options left for the caller to consume.
    Scaled bodies have no unfused fallback, so only QUACK-resolving backends pass.
    """
    if kernel_options.get("backend", "TRITON") not in ("AUTO", "QUACK"):
        raise NotImplementedError(f"FlexGEMM {api_name} requires backend='QUACK'")
    if len(gemm_args) != 4:
        raise RuntimeError(
            f"FlexGEMM {api_name} expects gemm_args=(mat_a, mat_b, scale_a, scale_b)"
        )
    mat_a, mat_b, scale_a_arg, scale_b_arg = gemm_args
    options = dict(gemm_kwargs)
    for name in ("scale_recipe_a", "scale_recipe_b"):
        if name not in options:
            raise RuntimeError(f"missing required {api_name} option {name!r}")

    def enum_values(name: str, enum_type: type[Enum]) -> tuple[int, ...]:
        value = options.pop(name, None)
        if value is None and enum_type is torch.nn.functional.SwizzleType:
            return ()
        return scaled_mm_enum_values(value, name, enum_type)

    scaling, swizzle = torch.nn.functional.ScalingType, torch.nn.functional.SwizzleType
    call = ScaledGemmCall(
        mat_a,
        mat_b,
        scaled_mm_arg_list(scale_a_arg, "scale_a"),
        scaled_mm_arg_list(scale_b_arg, "scale_b"),
        enum_values("scale_recipe_a", scaling),
        enum_values("scale_recipe_b", scaling),
        enum_values("swizzle_a", swizzle),
        enum_values("swizzle_b", swizzle),
        options.pop("output_dtype", torch.bfloat16),
    )
    if options.pop("bias", None) is not None:
        raise NotImplementedError(
            f"FlexGEMM {api_name} tensor bias is not supported yet"
        )
    contraction_dim = tuple(options.pop("contraction_dim", ()))
    if contraction_dim or options.pop("use_fast_accum", False):
        raise NotImplementedError(
            f"FlexGEMM {api_name} does not support custom contraction or fast accumulation"
        )
    return call, options


def flex_gemm_scaled_mm(
    gemm_args: tuple[Any, ...],
    epilogue_fn: Callable[[Any], Any],
    gemm_kwargs: dict[str, Any],
    kernel_options: dict[str, Any],
) -> Any:
    """Normalize the public scaled-mm call without allowing an unfused fallback."""
    call, options = normalize_scaled_gemm_call(
        "F.scaled_mm", gemm_args, gemm_kwargs, kernel_options
    )
    if options:
        raise RuntimeError(
            f"unsupported FlexGEMM F.scaled_mm options: {sorted(options)}"
        )
    validate_scaled_mm(
        call.mat_a,
        call.mat_b,
        call.scale_a,
        call.scale_b,
        call.recipe_a,
        call.recipe_b,
        call.swizzle_a,
        call.swizzle_b,
    )
    scale_a_end = 2 + len(call.scale_a)

    def body_fn(*args: Any) -> Any:
        return epilogue_fn(
            torch.ops.aten._scaled_mm_v2.default(
                args[0],
                args[1],
                list(args[2:scale_a_end]),
                list(call.recipe_a),
                list(call.swizzle_a),
                list(args[scale_a_end:]),
                list(call.recipe_b),
                list(call.swizzle_b),
                None,
                call.output_dtype,
                [],
                False,
            )
        )

    return flex_gemm_hop(
        torch.ops.aten.mm.default,
        body_fn,
        (call.mat_a, call.mat_b, *call.scale_a, *call.scale_b),
        {"flex_gemm_op": "scaled_mm"},
        kernel_options,
    )


def flex_gemm_scaled_grouped_mm(
    gemm_args: tuple[Any, ...],
    epilogue_fn: Callable[[Any], Any],
    gemm_kwargs: dict[str, Any],
    kernel_options: dict[str, Any],
) -> Any:
    """Normalize the public scaled grouped call; ``offs`` becomes a tensor operand."""
    call, options = normalize_scaled_gemm_call(
        "F.scaled_grouped_mm", gemm_args, gemm_kwargs, kernel_options
    )
    offs = options.pop("offs", None)
    if options:
        raise RuntimeError(
            f"unsupported FlexGEMM F.scaled_grouped_mm options: {sorted(options)}"
        )
    validate_scaled_grouped_mm(
        call.mat_a,
        call.mat_b,
        call.scale_a,
        call.scale_b,
        call.recipe_a,
        call.recipe_b,
        call.swizzle_a,
        call.swizzle_b,
        offs,
        call.output_dtype,
    )
    scale_a_end = 2 + len(call.scale_a)
    scale_b_end = scale_a_end + len(call.scale_b)

    def body_fn(*args: Any) -> Any:
        return epilogue_fn(
            torch.ops.aten._scaled_grouped_mm_v2.default(
                args[0],
                args[1],
                list(args[2:scale_a_end]),
                list(call.recipe_a),
                list(call.swizzle_a),
                list(args[scale_a_end:scale_b_end]),
                list(call.recipe_b),
                list(call.swizzle_b),
                args[scale_b_end],
                None,
                call.output_dtype,
                [],
                False,
            )
        )

    return flex_gemm_hop(
        torch.ops.aten._grouped_mm.default,
        body_fn,
        (call.mat_a, call.mat_b, *call.scale_a, *call.scale_b, offs),
        {"flex_gemm_op": "scaled_grouped_mm"},
        kernel_options,
    )


def flex_gemm_grouped_mm(
    gemm_op: torch._ops.OpOverload,
    gemm_args: tuple[Any, ...],
    epilogue_fn: Callable[[Any], Any],
    gemm_kwargs: dict[str, Any],
    kernel_options: dict[str, Any],
) -> Any:
    """Normalize variable-length-M/K grouped GEMM with ``offs`` as a tensor operand.

    ``offs`` moves from ``gemm_kwargs`` into the HOP's tensor operands so Dynamo
    and the body graph carry it as a tensor rather than a constant.
    """
    if len(gemm_args) != 2:
        raise RuntimeError(
            "FlexGEMM grouped_mm expects gemm_args=(mat_a, mat_b) and "
            "gemm_kwargs={'offs': offs}"
        )
    mat_a, mat_b = gemm_args
    options = dict(gemm_kwargs)
    offs = options.pop("offs", None)
    if options.pop("bias", None) is not None:
        raise NotImplementedError("FlexGEMM grouped_mm bias is not supported yet")
    if options.pop("out_dtype", None) is not None:
        raise NotImplementedError("FlexGEMM grouped_mm out_dtype is not supported yet")
    if options:
        raise RuntimeError(
            f"unsupported FlexGEMM grouped_mm options: {sorted(options)}"
        )
    if (
        not isinstance(offs, torch.Tensor)
        or not isinstance(mat_a, torch.Tensor)
        or not isinstance(mat_b, torch.Tensor)
        or mat_a.ndim != 2
        or mat_b.ndim not in (2, 3)
    ):
        raise NotImplementedError(
            "FlexGEMM grouped_mm supports variable-length-M (2-D A, 3-D B) or "
            "variable-length-K (2-D A, 2-D B) with an int32 offs tensor; "
            "3-D A and offs=None are not supported"
        )

    def body_fn(*args: Any) -> Any:
        return epilogue_fn(gemm_op(*args))

    return flex_gemm_hop(gemm_op, body_fn, (mat_a, mat_b, offs), {}, kernel_options)


def flex_gemm(
    gemm_op: Callable[..., Any],
    gemm_args: tuple[Any, ...],
    epilogue_fn: Callable[[Any], Any],
    *,
    gemm_kwargs: dict[str, Any] | None = None,
    kernel_options: dict[str, Any] | None = None,
) -> Any:
    if gemm_kwargs is None:
        gemm_kwargs = {}
    if kernel_options is None:
        kernel_options = {}
    if gemm_op in (
        torch.ops.aten._scaled_mm_v2,
        torch.ops.aten._scaled_mm_v2.default,
    ):
        raise RuntimeError(
            "FlexGEMM direct aten._scaled_mm_v2 calls are unsupported; "
            "use torch.nn.functional.scaled_mm"
        )
    if gemm_op in (
        torch._scaled_grouped_mm,
        torch.ops.aten._scaled_grouped_mm,
        torch.ops.aten._scaled_grouped_mm.default,
        torch.ops.aten._scaled_grouped_mm_v2,
        torch.ops.aten._scaled_grouped_mm_v2.default,
    ):
        raise RuntimeError(
            "FlexGEMM direct scaled grouped GEMM op calls are unsupported; "
            "use torch.nn.functional.scaled_grouped_mm"
        )
    if gemm_op is torch.nn.functional.scaled_mm:
        return flex_gemm_scaled_mm(gemm_args, epilogue_fn, gemm_kwargs, kernel_options)
    if gemm_op is torch.nn.functional.scaled_grouped_mm:
        return flex_gemm_scaled_grouped_mm(
            gemm_args, epilogue_fn, gemm_kwargs, kernel_options
        )

    gemm_op = cast(torch._ops.OpOverload, FLEX_GEMM_OP_ALIASES.get(gemm_op, gemm_op))
    if gemm_op is torch.ops.aten._grouped_mm.default:
        return flex_gemm_grouped_mm(
            gemm_op, gemm_args, epilogue_fn, gemm_kwargs, kernel_options
        )

    def body_fn(*args: Any) -> Any:
        # Keep the traced body positional-only; the HOP carries gemm_kwargs for lowering.
        return epilogue_fn(gemm_op(*args, **gemm_kwargs))

    return flex_gemm_hop(gemm_op, body_fn, gemm_args, gemm_kwargs, kernel_options)


@flex_gemm_hop.py_impl(DispatchKey.CompositeExplicitAutograd)
def flex_gemm_dense(gemm_op, body_fn, args, kwargs, kernel_options):
    return body_fn(*args)


@torch.library.custom_op("flex_gemm::autograd_not_implemented", mutates_args=())
def flex_gemm_autograd_not_implemented(
    grad: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    raise NotImplementedError(
        "Autograd not implemented for flex_gemm; wrap the call in a "
        "torch.autograd.Function with an explicit backward"
    )


@flex_gemm_autograd_not_implemented.register_fake
def _flex_gemm_autograd_not_implemented_fake(
    grad: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(like)


class FlexGemmNoAutograd(torch.autograd.Function):
    """Attach the HOP outputs to the differentiable inputs; backward raises when run.

    ``autograd_not_implemented(deferred_error=True)`` detaches the outputs, so under
    AOTAutograd the inputs look unused and compiled backward silently yields None
    grads. Raising directly in ``backward`` would fail at trace time instead, so the
    raise goes through a custom op (fake impl succeeds) that consumes the incoming
    gradient, which also keeps the partitioner from hoisting it into the forward.
    """

    @staticmethod
    def forward(ctx, result, *grad_args):
        ctx.save_for_backward(*grad_args)
        return result

    @staticmethod
    def backward(ctx, *grads):
        return None, *(
            flex_gemm_autograd_not_implemented(grads[0], like)
            for like in ctx.saved_tensors
        )


@flex_gemm_hop.py_autograd_impl
def flex_gemm_autograd(gemm_op, body_fn, args, kwargs, kernel_options):
    with torch._C._AutoDispatchBelowAutograd():
        result = flex_gemm_hop(gemm_op, body_fn, args, kwargs, kernel_options)
    grad_args = [a for a in args if isinstance(a, torch.Tensor) and a.requires_grad]
    if not torch.is_grad_enabled() or not grad_args:
        return result
    flat_result, spec = pytree.tree_flatten(result)
    outputs = FlexGemmNoAutograd.apply(tuple(flat_result), *grad_args)
    return pytree.tree_unflatten(outputs, spec)


@register_fake(flex_gemm_hop)
def flex_gemm_fake_tensor_mode(gemm_op, body_fn, args, kwargs, kernel_options):
    return body_fn(*args)


@flex_gemm_hop.py_functionalize_impl
def flex_gemm_functionalize(ctx, gemm_op, body_fn, args, kwargs, kernel_options):
    unwrapped_args = ctx.unwrap_tensors(args)
    with ctx.redispatch_to_next():
        check_flex_gemm_alias_and_mutation(
            body_fn,
            unwrapped_args,
            hasattr(ctx, "mode") and ctx.mode.pre_dispatch,
        )
        return ctx.wrap_tensors(
            flex_gemm_hop(
                gemm_op,
                ctx.functionalize(body_fn),
                unwrapped_args,
                ctx.unwrap_tensors(kwargs),
                ctx.unwrap_tensors(kernel_options),
            )
        )


@flex_gemm_hop.py_impl(ProxyTorchDispatchMode)
def flex_gemm_proxy_torch_dispatch_mode(
    proxy_mode, gemm_op, body_fn, args, kwargs, kernel_options
):
    if proxy_mode.enable_tracing:
        flat_args = tuple(args)

        def tracing_body_fn(*flat_body_args):
            return body_fn(*flat_body_args)

        body_gemm_op = flex_gemm_body_gemm_op(gemm_op, kwargs)
        effective_backend = resolve_flex_gemm_backend(
            body_gemm_op, flat_args, kernel_options
        )
        effective_options = (
            kernel_options
            if effective_backend == kernel_options.get("backend")
            else {**kernel_options, "backend": effective_backend}
        )
        body_graph = reenter_make_fx(
            tracing_body_fn,
            subgraph_decomp_table=flex_gemm_body_decomposition_table(
                effective_options, proxy_mode.decomposition_table
            ),
        )(*flat_args)
        if effective_backend == "QUACK":
            apply_flex_gemm_body_graph_passes(body_graph, body_gemm_op)
        _, body_graph_name = unique_graph_id(proxy_mode, prefix="flex_gemm_body_graph")
        proxy_mode.tracer.root.register_module(body_graph_name, body_graph)
        proxy_args = pytree.tree_map(
            proxy_mode.tracer.unwrap_proxy,
            (gemm_op, body_graph, flat_args, kwargs, effective_options),
        )
        out_proxy = proxy_mode.tracer.create_proxy(
            "call_function",
            flex_gemm_hop,
            proxy_args,
            {},
            name="flex_gemm",
        )
        return track_tensor_tree(
            body_fn(*flat_args),
            out_proxy,
            constant=None,
            tracer=proxy_mode.tracer,
        )
    return flex_gemm_hop(gemm_op, body_fn, args, kwargs, kernel_options)
