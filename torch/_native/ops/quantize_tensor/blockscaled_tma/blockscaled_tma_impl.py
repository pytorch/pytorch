"""PyTorch-facing implementation for TMA-based block-scaled quantization."""

from typing import cast, NamedTuple, TypeAlias

import torch

from ..utils import _device_capability
from .blockscaled_tma_kernels import _compile_blockscaled_tma
from .blockscaled_tma_layout import (
    _BlockscaledTmaSpec,
    _build_blockscaled_tma_spec,
    _canonicalize_matrix_input,
    _plan_blockscaled_tma_launch,
    _plan_matrix_input,
    _restore_matrix_output,
    _SingleQuantDim,
)
from .blockscaled_tma_plan import BlockscaledTmaPlan


_INPUT_ALIGNMENT_BYTES = 16

_TwoTensorOutput: TypeAlias = tuple[torch.Tensor, torch.Tensor]
_FourTensorOutput: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
_BlockscaledTmaOutput: TypeAlias = _TwoTensorOutput | _FourTensorOutput


class _PreparedBlockscaledTmaLaunch(NamedTuple):
    """Host-side launch plan, allocated outputs, and normalized optional operands."""

    plan: BlockscaledTmaPlan | None
    output_k: torch.Tensor | None
    scale_k: torch.Tensor | None
    output_m: torch.Tensor | None
    scale_m: torch.Tensor | None


def _prepare_blockscaled_tma_launch(
    input: torch.Tensor,
    spec: _BlockscaledTmaSpec,
    plan: BlockscaledTmaPlan | None,
) -> _PreparedBlockscaledTmaLaunch:
    r"""Allocate output storage for a prevalidated launch plan."""

    pack_factor = spec.pack_factor
    output_m = scale_m = None
    if spec.do_dim_m:
        if spec.s_num_row_blk_m is None:
            raise AssertionError(
                f"expected s_num_row_blk_m, got {spec.s_num_row_blk_m}"
            )
        if spec.s_num_col_blk_m is None:
            raise AssertionError(
                f"expected s_num_col_blk_m, got {spec.s_num_col_blk_m}"
            )
        output_m = torch.empty(
            (spec.B_product, spec.K, spec.M // pack_factor)
            if spec.is_batched
            else (spec.K, spec.M // pack_factor),
            dtype=spec.storage_dtype,
            device=input.device,
        )
        scale_m = torch.empty(
            spec.B_product * spec.s_num_row_blk_m * spec.s_num_col_blk_m * 32 * 16,
            dtype=torch.uint8,
            device=input.device,
        )

    output_k = scale_k = None
    if spec.do_dim_k:
        if spec.s_num_row_blk_k is None:
            raise AssertionError(
                f"expected s_num_row_blk_k, got {spec.s_num_row_blk_k}"
            )
        if spec.s_num_col_blk_k is None:
            raise AssertionError(
                f"expected s_num_col_blk_k, got {spec.s_num_col_blk_k}"
            )
        output_k = torch.empty(
            (spec.B_product, spec.M, spec.K // pack_factor)
            if spec.is_batched
            else (spec.M, spec.K // pack_factor),
            dtype=spec.storage_dtype,
            device=input.device,
        )
        # Every slot is written by the kernel, so zero-initialization would launch a redundant
        # memset.
        if spec.is_scale_swizzled:
            scale_k = torch.empty(
                spec.B_product * spec.s_num_row_blk_k * spec.s_num_col_blk_k * 32 * 16,
                dtype=torch.uint8,
                device=input.device,
            )
        else:
            scale_k = torch.empty(
                spec.B_product * spec.M * (spec.K // spec.quant_block_size[1]),
                dtype=torch.uint8,
                device=input.device,
            )

    return _PreparedBlockscaledTmaLaunch(
        plan=plan,
        output_k=output_k,
        scale_k=scale_k,
        output_m=output_m,
        scale_m=scale_m,
    )


def _format_blockscaled_tma_output(
    spec: _BlockscaledTmaSpec,
    launch: _PreparedBlockscaledTmaLaunch,
) -> _BlockscaledTmaOutput:
    """Apply public dtypes and shapes to the allocated output storage."""

    output_k, scale_k = launch.output_k, launch.scale_k
    output_m, scale_m = launch.output_m, launch.scale_m

    if spec.do_dim_m:
        if output_m is None:
            raise AssertionError("expected output_m, got None")
        if scale_m is None:
            raise AssertionError("expected scale_m, got None")
        if spec.s_num_row_blk_m is None:
            raise AssertionError(
                f"expected s_num_row_blk_m, got {spec.s_num_row_blk_m}"
            )
        if spec.s_num_col_blk_m is None:
            raise AssertionError(
                f"expected s_num_col_blk_m, got {spec.s_num_col_blk_m}"
            )
        scale_m_shape = (1, spec.s_num_row_blk_m * spec.s_num_col_blk_m * 32 * 16)
        scale_m = scale_m.view(
            (spec.B_product, *scale_m_shape) if spec.is_batched else scale_m_shape
        ).view(spec.scale_dtype)
        scale_m = scale_m.transpose(-2, -1)
        output_m = output_m.view(spec.qdata_dtype).transpose(-2, -1)
    if spec.do_dim_k:
        if output_k is None:
            raise AssertionError("expected output_k, got None")
        if scale_k is None:
            raise AssertionError("expected scale_k, got None")
        if spec.s_num_row_blk_k is None:
            raise AssertionError(
                f"expected s_num_row_blk_k, got {spec.s_num_row_blk_k}"
            )
        if spec.s_num_col_blk_k is None:
            raise AssertionError(
                f"expected s_num_col_blk_k, got {spec.s_num_col_blk_k}"
            )
        if spec.is_scale_swizzled:
            scale_k_shape = (1, spec.s_num_row_blk_k * spec.s_num_col_blk_k * 32 * 16)
        else:
            scale_k_shape = (spec.M, spec.K // spec.quant_block_size[1])
        scale_k = scale_k.view(
            (spec.B_product, *scale_k_shape) if spec.is_batched else scale_k_shape
        )
        scale_k = scale_k.view(spec.scale_dtype)
        output_k = output_k.view(spec.qdata_dtype)

    if spec.do_dim_k and not spec.do_dim_m:
        if output_k is None:
            raise AssertionError("expected output_k, got None")
        if scale_k is None:
            raise AssertionError("expected scale_k, got None")
        return output_k, scale_k
    if spec.do_dim_m and not spec.do_dim_k:
        if output_m is None:
            raise AssertionError("expected output_m, got None")
        if scale_m is None:
            raise AssertionError("expected scale_m, got None")
        return output_m, scale_m
    if output_k is None:
        raise AssertionError("expected output_k, got None")
    if scale_k is None:
        raise AssertionError("expected scale_k, got None")
    if output_m is None:
        raise AssertionError("expected output_m, got None")
    if scale_m is None:
        raise AssertionError("expected scale_m, got None")
    return output_k, scale_k, output_m, scale_m


def _blockscaled_tma_impl_on_current_device(
    input: torch.Tensor,
    dim: _SingleQuantDim,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    *,
    dual: bool,
    quant_block_size: tuple[int, int],
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
    scaling_algorithm: int = 0,
    plane_scales: tuple[torch.Tensor, ...] = (),
) -> _BlockscaledTmaOutput:
    layout = _plan_matrix_input(
        input,
        dim,
        is_square_scaling,
        is_scale_swizzled,
        dual=dual,
        quant_block_size=quant_block_size,
    )
    spec = _build_blockscaled_tma_spec(
        layout,
        dual=dual,
        is_square_scaling=is_square_scaling,
        is_scale_swizzled=is_scale_swizzled,
        quant_block_size=quant_block_size,
        qdata_dtype=qdata_dtype,
        scaling_algorithm=scaling_algorithm,
    )
    plan = _plan_blockscaled_tma_launch(input, layout, spec)
    launch = _prepare_blockscaled_tma_launch(input, spec, plan)
    # CUDA cannot launch a zero-sized grid.
    if launch.plan is None:
        return _restore_matrix_output(
            _format_blockscaled_tma_output(spec, launch), layout
        )

    scale_k = scale_m = None
    plane_scale_rank = 0
    if plane_scales:
        plane_shape = tuple(
            1 if axis in layout.matrix_axes else size
            for axis, size in enumerate(input.shape)
        )
        # CuTe linearizes the first mode fastest. Reverse the canonical batch axes
        # to map grid.z to the original scale strides, including broadcast strides.
        batch_axes = tuple(
            axis for axis in reversed(layout.input_permutation)
            if axis not in layout.matrix_axes
        )
        scales = tuple(
            scale.expand(plane_shape)
            .permute(*batch_axes, *layout.matrix_axes)
            .squeeze((-2, -1))
            if batch_axes
            else scale.reshape(1)
            for scale in plane_scales
        )
        plane_scale_rank = scales[0].ndim
        if dual:
            scale_k, scale_m = scales[::-1] if layout.swap_dual_outputs else scales
        elif spec.do_dim_k:
            scale_k = scales[0]
        else:
            scale_m = scales[0]
    input = _canonicalize_matrix_input(input, layout)
    if input.data_ptr() % _INPUT_ALIGNMENT_BYTES:
        input = input.clone()

    fn = _compile_blockscaled_tma(
        input.dtype,
        launch.plan.tile_m_size,
        launch.plan.tile_k_size,
        launch.plan.cluster_k,
        launch.plan.needs_boundary_masking,
        spec.quant_orientation_id,
        spec.is_square_scaling,
        spec.is_scale_swizzled,
        spec.is_batched,
        spec.quant_block_size,
        spec.qdata_dtype,
        spec.scaling_algorithm,
        plane_scale_rank,
    )
    output_k, output_m = launch.output_k, launch.output_m
    tma_input = input
    pack_factor = spec.pack_factor
    if spec.is_batched:
        B0, _, B1, _ = input.shape
        tma_input = input.permute(1, 3, 2, 0)
        output_k = (
            output_k.view(B0, B1, spec.M, spec.K // pack_factor).permute(2, 3, 1, 0)
            if output_k is not None
            else None
        )
        output_m = (
            output_m.view(B0, B1, spec.K, spec.M // pack_factor).permute(2, 3, 1, 0)
            if output_m is not None
            else None
        )
    fn(
        tma_input,
        output_k,
        launch.scale_k,
        output_m,
        launch.scale_m,
        scale_k,
        scale_m,
        spec.M,
        spec.K,
        launch.plan.grid_m,
        launch.plan.grid_k,
    )
    return _restore_matrix_output(_format_blockscaled_tma_output(spec, launch), layout)


def _run_blockscaled_tma(
    input: torch.Tensor,
    dim: _SingleQuantDim,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    *,
    dual: bool,
    quant_block_size: tuple[int, int],
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
    scaling_algorithm: int = 0,
    plane_scales: tuple[torch.Tensor, ...] = (),
    **kwargs: object,
) -> _BlockscaledTmaOutput:
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise ValueError(f"unexpected keyword arguments: {unexpected}")
    if not isinstance(input, torch.Tensor):
        raise ValueError("blockscaled TMA input must be a torch.Tensor")
    if input.device.type != "cuda":
        raise ValueError("blockscaled TMA requires a CUDA input")

    device = input.get_device()
    capability = _device_capability(device)
    if capability < (10, 0):
        raise RuntimeError(
            "blockscaled TMA requires CUDA capability 10.0 or newer; "
            f"device {input.device} has capability {capability[0]}.{capability[1]}"
        )

    def launch_on_current_device() -> _BlockscaledTmaOutput:
        return _blockscaled_tma_impl_on_current_device(
            input,
            dim=dim,
            is_square_scaling=is_square_scaling,
            is_scale_swizzled=is_scale_swizzled,
            dual=dual,
            quant_block_size=quant_block_size,
            qdata_dtype=qdata_dtype,
            scaling_algorithm=scaling_algorithm,
            plane_scales=plane_scales,
        )

    if device == torch.cuda.current_device():
        return launch_on_current_device()
    with torch.cuda.device(device):
        return launch_on_current_device()


def _blockscaled_tma_impl(
    input: torch.Tensor,
    dim: _SingleQuantDim,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    *,
    quant_block_size: tuple[int, int] = (1, 32),
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
    scaling_algorithm: int = 0,
    plane_scales: tuple[torch.Tensor, ...] = (),
    **kwargs: object,
) -> _TwoTensorOutput:
    r"""_blockscaled_tma_impl(input, dim, is_square_scaling, is_scale_swizzled, *, quant_block_size, qdata_dtype=torch.float8_e4m3fn, scaling_algorithm=0, plane_scales=(), **kwargs) -> tuple[Tensor, Tensor]

    Quantize an N-D tensor to MXFP8, MXFP4, or NVFP4 along ``dim[-1]``.

    MXFP uses ``quant_block_size=(1, 32)``; NVFP4 uses ``(1, 16)`` with
    supplied per-plane decoding scales. Square scaling is only supported
    for MXFP8. The examples below describe the MXFP configuration.

    ``dim`` defines a logical 2D matrix plane; all other axes are batch axes.
    Layouts admitting a 2D or 4D TMA view can avoid copying. Other layouts,
    including trailing batch axes that prevent such a view, are made
    contiguous. For otherwise view-compatible inputs, compact or square
    scaling copies when ``dim[-1]`` is the physically slower matrix axis.
    Swizzled scaling also copies in that orientation if the faster matrix
    axis has size not divisible by 16. Canonical storage with an unaligned
    pointer is cloned to meet the 16-byte alignment requirement.

    .. note::
        These copy conditions describe the current kernel. Whether an input
        uses a view or is materialized is an implementation detail, not a
        public API guarantee. The output properties below apply to either path.

    Args:
        input (Tensor): CUDA tensor with at least two dimensions on an SM100+
            GPU, with dtype float16, bfloat16, or float32.
        dim (tuple[int, int]): Ordered pair of distinct positive or negative
            axes, outer then inner in the logical matrix plane. The second
            selects the block-scaled axis and must have size divisible by 32.
            For 2D input, ``(0, 1)`` or ``(-2, -1)`` quantizes columns, while
            ``(1, 0)`` or ``(-1, -2)`` quantizes rows. Lists are not accepted.
        is_square_scaling (bool): Use 32x32 instead of 1x32 scale blocks.
            Requires swizzled scales and both selected axes divisible by 32.
        is_scale_swizzled (bool): Return swizzled scales if ``True``; compact
            scales otherwise.
        quant_block_size (tuple[int, int]): Base
            quantization block dimensions, ``(1, 32)`` for MXFP or ``(1, 16)``
            for NVFP4.
        qdata_dtype (torch.dtype, optional): Quantized data format, either
            ``torch.float8_e4m3fn`` or ``torch.float4_e2m1fn_x2``. FP4 does not
            support square scaling. Default: ``torch.float8_e4m3fn``.
        scaling_algorithm (int, optional): Value of the selected
            :class:`torch.nn.functional.ScalingAlgorithm`. Defaults to MXFP E8M0.
        plane_scales (tuple[Tensor, ...], optional): One FP32 decoding scale
            tensor for NVFP4, broadcastable across the batch axes and singleton
            on both matrix axes. MXFP uses the default empty tuple.
        **kwargs: No additional keyword arguments are accepted.

    Returns:
        tuple[Tensor, Tensor]: ``(qdata, scales)``. FP4 packs pairs along the
            quantized axis, halving that axis; scales retain their layouts.
            ``qdata`` has dtype ``qdata_dtype`` and the input's axis order, but need not
            retain its strides. For 2D input of shape
            ``(M, K)`` with MXFP8, qdata strides are ``(K, 1)`` for ``dim=(0, 1)`` or
            ``(1, M)`` for ``dim=(1, 0)``. ``scales`` have dtype
            ``torch.float8_e8m0fnu`` for MXFP or ``torch.float8_e4m3fn`` for
            NVFP4. In the selected matrix axis order ``(outer, inner)``, compact
            scales have shape ``(outer, inner // block_size)``. Swizzled scales
            have shape ``(1, N)``, where
            ``N = ceil(outer / 128) * ceil(inner / (4 * block_size)) * 512`` and
            ``block_size`` is 32 for MXFP and 16 for NVFP4.
            Batch axes retain their positions in both outputs: for input
            ``(B0, M, B1, K, B2)`` and ``dim=(1, 3)``, swizzled scales have
            shape ``(B0, 1, B1, N, B2)``.

    Examples::
        >>> # xdoctest: +SKIP("requires NVIDIA SM100+ and CuTeDSL")
        >>> x = torch.zeros((128, 256), dtype=torch.bfloat16, device="cuda")
        >>> qdata, scales = _blockscaled_tma_impl(x, (1, 0), False, True)
        >>> qdata.stride()
        (1, 128)
    """
    return cast(
        _TwoTensorOutput,
        _run_blockscaled_tma(
            input,
            dim,
            is_square_scaling,
            is_scale_swizzled,
            dual=False,
            quant_block_size=quant_block_size,
            qdata_dtype=qdata_dtype,
            scaling_algorithm=scaling_algorithm,
            plane_scales=plane_scales,
            **kwargs,
        ),
    )


def _blockscaled_tma_impl_dual(
    input: torch.Tensor,
    *,
    dim: _SingleQuantDim = (-2, -1),
    is_square_scaling: bool = False,
    quant_block_size: tuple[int, int] = (1, 32),
    qdata_dtype: torch.dtype = torch.float8_e4m3fn,
    scaling_algorithm: int = 0,
    plane_scales: tuple[torch.Tensor, ...] = (),
) -> _FourTensorOutput:
    r"""_blockscaled_tma_impl_dual(input, *, dim=(-2, -1), is_square_scaling=False, quant_block_size=(1, 32), qdata_dtype=torch.float8_e4m3fn, scaling_algorithm=0, plane_scales=()) -> tuple[Tensor, Tensor, Tensor, Tensor]

    Quantize both matrix axes of an N-D tensor in one kernel launch.

    MXFP uses 1x32 blocks; NVFP4 uses 1x16 blocks and a supplied per-plane
    decoding scale for each orientation. Both return swizzled scales.
    Square scaling is only supported for MXFP8. Scale shapes are the same
    for 1x32 and 32x32 scaling.

    Args:
        input (Tensor): CUDA tensor with the layout and dtypes described by
            :func:`_blockscaled_tma_impl`. Both selected axes must have sizes
            divisible by 32. Inputs not admitting a 2D or 4D TMA view are
            materialized as described by :func:`_blockscaled_tma_impl`.
        dim (tuple[int, int], optional): Ordered matrix-axis pair. Both this
            pair and its reverse are quantized. All other axes are batch axes.
            Default: ``(-2, -1)``.
        is_square_scaling (bool, optional): Use shared 32x32 scale blocks for
            both output orientations. Default: ``False``.
        quant_block_size (tuple[int, int], optional): Base quantization block
            dimensions, ``(1, 32)`` for MXFP or ``(1, 16)`` for NVFP4.
            Default: ``(1, 32)``.
        qdata_dtype (torch.dtype, optional): Quantized data format, either
            ``torch.float8_e4m3fn`` or ``torch.float4_e2m1fn_x2``.
            Default: ``torch.float8_e4m3fn``.
        scaling_algorithm (int, optional): Value of the selected
            :class:`torch.nn.functional.ScalingAlgorithm`. Defaults to MXFP E8M0.
        plane_scales (tuple[Tensor, ...], optional): Two FP32 decoding scale
            tensors for NVFP4, one per orientation in output order. Each uses
            the same broadcast rules as in :func:`_blockscaled_tma_impl`.
            MXFP uses the default empty tuple.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor]: ``(q_first, s_first, q_reverse,
            s_reverse)``. The first pair quantizes ``dim[-1]``; the reverse
            pair quantizes ``dim[0]``. Results retain the input's logical axis
            order, with batch axes in their original positions, but need not retain its
            strides. Scale shapes follow :func:`_blockscaled_tma_impl` for
            each axis, regardless of input layout. FP4 halves each result
            along its quantized axis, packing pairs with the first value in the
            low nibble.

    Examples::
        >>> # xdoctest: +SKIP("requires NVIDIA SM100+ and CuTeDSL")
        >>> x = torch.zeros((128, 256), dtype=torch.bfloat16, device="cuda")
        >>> q_k, s_k, q_m, s_m = _blockscaled_tma_impl_dual(x)
    """
    return cast(
        _FourTensorOutput,
        _run_blockscaled_tma(
            input,
            dim,
            is_square_scaling,
            True,
            dual=True,
            quant_block_size=quant_block_size,
            qdata_dtype=qdata_dtype,
            scaling_algorithm=scaling_algorithm,
            plane_scales=plane_scales,
        ),
    )
