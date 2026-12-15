from __future__ import annotations

import math
import sys
import threading
import warnings
from typing import Any, get_args, TYPE_CHECKING

import torch
from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND as PromotionKind,
    is_cpu_scalar_tensor as _is_wrapped_scalar,
    is_non_overlapping_and_dense_or_false,
    make_contiguous_strides_for,
)
from torch._tensor_iterator import TensorIterator

from ... import cutedsl_utils as cu
from ...cutedsl.config import (
    POINTWISE_ARCH_MAJORS as _ARCH_MAJORS,
    POINTWISE_HOST_CACHE_LIMIT,
    POINTWISE_OVERRIDE_CAPABILITIES as _CAPABILITIES,
)
from ...registry import _resolve_overload
from ...utils import capability as cap
from ...utils.lazy import LazyModule
from ...utils.operator import variant_aten_name
from ...utils.scalar import check_scalar, f32, round_float
from ...utils.tensor import can_use_32bit_indexing, const_data_ptr
from .layout import output_strides, row_gap_view
from .signature import Functor, inspect_functor, specialize
from .table import (
    _INT_DTYPES,
    POINTWISE_DEF_TABLE,
    POINTWISE_VARIANTS,
    PointwiseDef,
    PointwiseVariant,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ...cutedsl import dtypes as dt
    from . import kernel as K, ops, transpose_copy as TC
    from ._types import CacheKey, Number, OperatorResult, Shape, TransposeSpec
    from .signature import Signature
else:
    # Keep cutlass and kernel imports lazy during `import torch`.
    dt = LazyModule("torch._native.cutedsl.dtypes")
    K = LazyModule("torch._native.ops.pointwise.kernel")
    ops = LazyModule("torch._native.ops.pointwise.ops")
    TC = LazyModule("torch._native.ops.pointwise.transpose_copy")


_SUPPORTED = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_COMPLEX_CAST_WARNED = False


def _warn_native(message: str) -> None:
    stacklevel = 1
    frame = sys._getframe()
    package = torch.__path__[0]
    while frame is not None and frame.f_code.co_filename.startswith(package):
        stacklevel += 1
        frame = frame.f_back
    del frame
    warnings.warn(message, stacklevel=stacklevel)


# Complex and float8 conversions use ATen.
_CONV_DTYPES = (
    _SUPPORTED
    + _INT_DTYPES
    + (
        torch.int8,
        torch.int16,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    )
)
_CONV_STORAGE_DTYPES = _CONV_DTYPES + (torch.bool,)


def _layouts_serveable(ins: Sequence[torch.Tensor]) -> bool:
    if all(t.is_contiguous() for t in ins):
        return True
    arrays = [t for t in ins if t.numel() != 1]
    if arrays and all(
        t.shape == arrays[0].shape
        and t.stride() == arrays[0].stride()
        and is_non_overlapping_and_dense_or_false(t)
        for t in arrays
    ):
        return True
    gaps = {row_gap_view(t) for t in ins if not t.is_contiguous()}
    if not gaps:
        return True
    if None in gaps:
        return False
    if len(gaps) > 1:
        return False  # Different pitches need the TMA planner.
    # Contiguous operands have different row geometry from padded operands.
    return all(row_gap_view(t) in gaps for t in ins)


def _device_ref(ins: Sequence[torch.Tensor]) -> torch.Tensor | None:
    return next((t for t in ins if not _is_wrapped_scalar(t)), None)


def _layout_operands(
    row: PointwiseDef, ins: Sequence[torch.Tensor]
) -> tuple[tuple[torch.dtype, Shape, Shape], ...]:
    operands = ins[::-1] if row.aten == "rsub.Tensor" else ins
    return tuple((t.dtype, tuple(t.shape), t.stride()) for t in operands)


def _needs_native_narrowing(source: torch.dtype, destination: torch.dtype) -> bool:
    # c10 narrows these types through FP32; the executor's scalar cast is direct.
    return destination in (torch.float16, torch.bfloat16) and (
        source is torch.float64
        or (not source.is_floating_point and source.itemsize >= 4)
    )


def _supported(t: object, dtypes: Sequence[torch.dtype]) -> bool:
    # Resolving lazy neg/conj views can redispatch through copy_.
    return (
        isinstance(t, torch.Tensor)
        and not cap.is_traced(t)
        and t.dtype in dtypes
        and t.numel() > 0
        and can_use_32bit_indexing(t)
        and not t.is_neg()
        and not t.is_conj()
    )


def _scalars(
    row: PointwiseDef,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    compute: torch.dtype | None = None,
) -> tuple[Any, ...]:
    # Optional defaults depend on the result dtype; conditions leave them unresolved.
    pos = args[row.nin :]
    opt = row.optional_defaults or {}
    out = []
    for i, name in enumerate(row.scalars):
        if name in kwargs and kwargs[name] is not None:
            out.append(kwargs[name])
            continue
        if i < len(pos) and pos[i] is not None:
            out.append(pos[i])
            continue
        if name in opt:
            out.append(opt[name](compute) if compute is not None else None)
            continue
        out.append(row.scalar_defaults[i] if row.scalar_defaults else 1)
    if row.aten == "celu" and not isinstance(out[0], complex):
        alpha = out[0]
        return alpha, 1.0, 1.0 / float(alpha) if alpha != 0 else 0.0
    return tuple(out)


def _mode_of(row: PointwiseDef, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if row.mode_kwarg in kwargs:
        return kwargs[row.mode_kwarg]
    tail = args[row.nin + len(row.scalars) :]
    return tail[0] if tail else None


def _functor_and_promotion(
    row: PointwiseDef,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Functor | None, PromotionKind | None]:
    fn: Functor | None = row.fn
    promotion = row.promotion
    if row.mode_kwarg is not None:
        mode = _mode_of(row, args, kwargs)
        fn = (row.mode_fns or {}).get(mode)
        promotion = (row.mode_promotion or {}).get(mode, row.promotion)
    if fn is not None and fn.name in ("_floor_divide_int", "_div_trunc_int"):
        if any(t.dtype.is_floating_point for t in args[: row.nin]):
            name = "_floor_divide" if fn.name == "_floor_divide_int" else "_div_trunc"
            fn = Functor(name + "_cpu" if _is_wrapped_scalar(args[1]) else name)
    if fn is not None and fn.name == "_div" and _is_wrapped_scalar(args[1]):
        fn = Functor("_mul")
    return fn, promotion


def _signature(
    row: PointwiseDef,
    inputs: Sequence[torch.Tensor],
    promotion: PromotionKind | None = None,
    fn: Functor | None = None,
    scalars: Sequence[Number | None] = (),
    out: torch.Tensor | None = None,
) -> Signature:
    promotion = row.promotion if promotion is None else promotion
    function = ops.get_fn(fn or row.fn)
    annotations, _ = inspect_functor(function)
    scalar_inputs = [
        torch._C._wrapped_scalar_tensor(value)
        for value, annotation in zip(scalars, annotations[row.nin :])
        if value is not None and get_args(annotation)[1:] == ("storage",)
    ]
    iterator = TensorIterator(
        outputs=[None],
        const_inputs=[*inputs, *scalar_inputs],
        check_all_same_device=False,
        promote_inputs_to_common_dtype=True,
        promote_integer_inputs_to_float=promotion is PromotionKind.INT_TO_FLOAT,
        cast_common_dtype_to_outputs=promotion is not PromotionKind.ALWAYS_BOOL,
        static_dtype=torch.bool if promotion is PromotionKind.ALWAYS_BOOL else None,
        static_device=torch.device("meta"),
    )
    common = iterator.common_dtype
    if common is None:
        raise RuntimeError("pointwise inputs have no common dtype")
    result = (
        out.dtype
        if out is not None and any(get_args(a)[1:] == ("output",) for a in annotations)
        else iterator.output().dtype
    )
    return specialize(function, common, result, row.nout)


def _out_tensor(
    variant: PointwiseVariant,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if variant == "out":
        return kwargs.get("out")
    if variant == "inplace":
        return args[0] if args else None
    return None


def _make_dtype_cond(
    row: PointwiseDef, variant: PointwiseVariant
) -> Callable[[Sequence[torch.Tensor], torch.dtype, torch.Tensor | None], bool]:
    """Bind input dtype preconditions and output casts without hardware/layout checks."""
    out_name = variant_aten_name(row.aten, variant) if variant == "out" else None
    out_op = _resolve_overload("aten", out_name) if out_name is not None else None
    generated_out = out_op is not None and torch.Tag.generated in out_op.tags

    def cond(
        inputs: Sequence[torch.Tensor],
        result_dtype: torch.dtype,
        target: torch.Tensor | None,
    ) -> bool:
        if row.precondition is not None and not row.precondition(inputs, target):
            return False
        if target is None:
            return True
        return (
            target.dtype in _CONV_STORAGE_DTYPES
            and torch.can_cast(result_dtype, target.dtype)
            and not (
                (row.exact_out_dtype or generated_out) and target.dtype != result_dtype
            )
            and not _needs_native_narrowing(result_dtype, target.dtype)
        )

    return cond


def _make_cond(row: PointwiseDef, variant: PointwiseVariant) -> Callable[..., bool]:
    dtype_cond = _make_dtype_cond(row, variant)
    base = _SUPPORTED if row.dtypes is None else row.dtypes
    ints = row.int_dtypes or (_INT_DTYPES if row.int_via_float else ())
    dtypes = tuple(base) + tuple(ints)

    def cond(*args: Any, **kwargs: Any) -> bool:
        ins = args[: row.nin]
        if len(ins) < row.nin or not all(isinstance(t, torch.Tensor) for t in ins):
            return False
        ref = _device_ref(ins)
        if ref is None or cap.is_traced(ref):
            return False
        if not (
            cap.device_ok(ref, _ARCH_MAJORS, capabilities=_CAPABILITIES)
            and cap.on_current_device(ref)
        ):
            return False
        cpu_inputs = [i for i, t in enumerate(ins) if _is_wrapped_scalar(t)]
        if len(cpu_inputs) > 1 or (
            row.cpu_scalar_inputs is not None
            and any(i not in row.cpu_scalar_inputs for i in cpu_inputs)
        ):
            return False
        tgt = _out_tensor(variant, args, kwargs)
        if variant != "functional":
            if not (
                isinstance(tgt, torch.Tensor)
                and not cap.is_traced(tgt)
                and is_non_overlapping_and_dense_or_false(tgt)
                and tgt.device == ref.device
                and const_data_ptr(tgt) % 16 == 0
            ):
                return False
        if not all(_supported(t, dtypes) for t in ins):
            return False
        if any(
            t.device != ref.device and i not in cpu_inputs for i, t in enumerate(ins)
        ):
            return False
        # Host scalar reads cannot be replayed by CUDA graphs.
        if cpu_inputs and torch.cuda.is_current_stream_capturing():
            return False
        scalars = _scalars(row, args, kwargs)
        if any(isinstance(s, complex) for s in scalars):
            return False
        if row.aten in ("add.Tensor", "sub.Tensor", "rsub.Tensor"):
            alpha = scalars[0]
            if isinstance(alpha, bool) or (
                isinstance(alpha, float)
                and not any(t.dtype.is_floating_point for t in ins)
            ):
                return False
        if row.aten == "celu" and scalars[0] == 0:
            return False
        if row.aten == "softshrink":
            lambd = scalars[0]
            if not (0 <= lambd <= torch.finfo(ins[0].dtype).max):
                return False
        if row.aten == "clamp":
            if all(s is None for s in scalars):
                return False
            if not ins[0].dtype.is_floating_point and any(
                isinstance(s, float) for s in scalars
            ):
                return False
        functor, promotion = _functor_and_promotion(row, args, kwargs)
        if row.mode_kwarg is not None:
            if functor is None:
                return False
            # Float div floor/trunc via fmod is inexact; defer to ATen's exact kernels.
            if row.mode_int_only and _mode_of(row, args, kwargs) in row.mode_int_only:
                if any(t.dtype.is_floating_point for t in ins):
                    return False
        signature = _signature(row, ins, promotion, functor, scalars, tgt)
        result = signature.results[0]
        try:
            for scalar, dtype in zip(
                scalars, signature.arguments[len(ins) :], strict=True
            ):
                if scalar is not None:
                    check_scalar(scalar, dtype)
            for index, value in enumerate(ins):
                if index in cpu_inputs:
                    scalar = value.item()
                    scalar_dtype = signature.input_dtype(index, True)
                    if value.dtype.is_floating_point and not math.isfinite(scalar):
                        return False
                    check_scalar(scalar, scalar_dtype)
        except (OverflowError, ValueError):
            return False
        basic_layout = _layouts_serveable(ins)
        try:
            bshape = torch.broadcast_shapes(*(t.shape for t in ins))
        except RuntimeError:
            return False
        if math.prod(bshape) >= 2**31 - 1:
            return False
        if not dtype_cond(ins, result, tgt):
            return False
        if variant != "functional":
            if row.aten != "threshold":
                torch._C._assert_tensor_overlap(tgt, list(ins))
            if tuple(tgt.shape) != tuple(bshape):
                return False
        if any(
            i not in cpu_inputs and _needs_native_narrowing(t.dtype, signature.storage)
            for i, t in enumerate(ins)
        ):
            return False
        if not basic_layout:
            dtype = tgt.dtype if isinstance(tgt, torch.Tensor) else result
            return (
                row.nout == 1
                and K.tma_eligible(
                    ins,
                    tuple(bshape),
                    dtype,
                    tgt,
                    out_strides=output_strides(_layout_operands(row, ins), dtype)
                    if variant == "functional"
                    else None,
                )
                is not None
            )
        return True

    return cond


def _make_impl(
    row: PointwiseDef, variant: PointwiseVariant
) -> Callable[..., OperatorResult]:
    def _run_into(
        targets: Sequence[torch.Tensor],
        ins: Sequence[torch.Tensor],
        scalars: Sequence[Any],
        signature: Signature,
        fn_override: Functor | None = None,
    ) -> None:
        compute = signature.compute
        ct = dt.torch2cute[compute]
        casts = tuple(
            signature.input_dtype(k, _is_wrapped_scalar(t)) for k, t in enumerate(ins)
        )
        consts = tuple(
            dt.scalar_arg(s, dtype)
            for s, dtype in zip(scalars, signature.arguments[len(ins) :], strict=True)
        )
        out_dtypes = tuple(t.dtype for t in targets)
        fn = fn_override or row.fn
        K.run(
            ops.get_fn(fn),
            (row.aten,),
            len(ins),
            row.nout,
            consts,
            ct,
            ins,
            out_dtypes,
            out=targets,
            input_casts=casts,
            result_dtypes=signature.results,
        )

    def _targets(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ins: Sequence[torch.Tensor],
        signature: Signature,
    ) -> list[torch.Tensor]:
        ref = _device_ref(ins)
        if ref is None:
            raise AssertionError("pointwise impl reached with no device operand")
        if variant == "functional":
            bshape = torch.broadcast_shapes(*(t.shape for t in ins))
            operands = _layout_operands(row, ins)
            return [
                torch.empty_strided(
                    bshape, output_strides(operands, d), device=ref.device, dtype=d
                )
                for d in signature.results
            ]
        if variant == "out":
            out = kwargs["out"]
            return list(out) if isinstance(out, (tuple, list)) else [out]
        return [args[0]]

    def impl(*args: Any, **kwargs: Any) -> OperatorResult:
        ins = args[: row.nin]
        fn_override, promotion = _functor_and_promotion(row, args, kwargs)
        cpu_divisor = (
            row.fn.name == "_div"
            and fn_override is not None
            and fn_override.name == "_mul"
        )
        signature = _signature(
            row,
            ins,
            promotion,
            fn_override,
            _scalars(row, args, kwargs),
            _out_tensor(variant, args, kwargs),
        )
        scalars = _scalars(row, args, kwargs, signature.results[0])
        targets = _targets(args, kwargs, ins, signature)
        if cpu_divisor:
            # ATen takes the reciprocal in FP64 before rounding to opmath.
            divisor = float(ins[1].item())
            inverse = (
                math.copysign(math.inf, divisor) if divisor == 0 else 1.0 / divisor
            )
            scalars = (f32(inverse) if signature.compute is torch.float32 else inverse,)
            ins = ins[:1]
        _run_into(targets, ins, scalars, signature, fn_override)
        return targets[0] if row.nout == 1 else tuple(targets)

    return impl


_TRANSPOSE_DTYPES = _CONV_STORAGE_DTYPES + (torch.complex64, torch.complex128)


def _conv_serveable(src: torch.Tensor, dst_dtype: torch.dtype) -> bool:
    return (
        isinstance(src, torch.Tensor)
        and not cap.is_traced(src)
        and src.layout is torch.strided
        and src.dtype in _TRANSPOSE_DTYPES
        and dst_dtype in _TRANSPOSE_DTYPES
        and cap.device_ok(src, _ARCH_MAJORS, capabilities=_CAPABILITIES)
    )


def _copy_intermediate(src_dtype: torch.dtype, dst_dtype: torch.dtype) -> torch.dtype:
    if src_dtype.is_floating_point:
        if dst_dtype in (torch.uint8, torch.int8, torch.int16):
            return torch.int64
        if dst_dtype is torch.uint16:
            return torch.uint32
    elif not dst_dtype.is_floating_point and dst_dtype is not torch.bool:
        if (
            not dst_dtype.is_signed
            and src_dtype.is_signed
            and torch.iinfo(dst_dtype).bits > torch.iinfo(src_dtype).bits
        ):
            return torch.int64
    return dst_dtype


def _storage_view(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    word = torch._utils._element_size(dtype)
    lanes = tensor.element_size() // word
    shape = tuple(tensor.shape) + ((lanes,) if lanes > 1 else ())
    strides = tuple(s * lanes for s in tensor.stride()) + ((1,) if lanes > 1 else ())
    return torch.empty(0, dtype=dtype, device=tensor.device).set_(
        tensor.untyped_storage(), tensor.storage_offset() * lanes, shape, strides
    )


def _run_conversion(
    aten_name: str, src: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    global _COMPLEX_CAST_WARNED

    original = target
    if not src._is_zerotensor() and src.shape != target.shape:
        src = src.expand(target.shape)
    zero = src._is_zerotensor()
    negative_in, negative_out = int(src.is_neg() and not zero), int(target.is_neg())
    conjugate = int((src.is_conj() and not zero) != target.is_conj())
    source_bool = src.dtype is torch.bool
    target.data_ptr()
    if (
        src.numel() != 0
        and not zero
        and src.dtype.is_complex
        and not (target.dtype.is_complex or target.dtype is torch.bool)
        and (not _COMPLEX_CAST_WARNED or torch.is_warn_always_enabled())
    ):
        _COMPLEX_CAST_WARNED = True
        _warn_native("Casting complex values to real discards the imaginary part")
    same_bool = source_bool and target.dtype is torch.bool
    linear_bool = (
        same_bool
        and TensorIterator(
            outputs=[target], const_inputs=[src], resize_outputs=False
        ).is_contiguous
    )
    if (
        src.dtype == target.dtype
        and negative_in == negative_out
        and not conjugate
        and not zero
        and (not same_bool or linear_bool)
    ):
        word = {1: torch.uint8, 2: torch.uint16, 4: torch.uint32, 8: torch.uint64}[
            min(src.element_size(), 8)
        ]
        inputs = [_storage_view(src, word)]
        output = _storage_view(target, word)
        function, consts, compute, indexed = ops.get_fn("_identity"), (), word, False
    elif src.dtype.is_complex and target.dtype is torch.bool and not zero:
        word = torch.float32 if src.dtype is torch.complex64 else torch.float64
        view = _storage_view(src, word)
        inputs = [view.select(-1, 0), view.select(-1, 1)]
        output = _storage_view(target, torch.int8)
        function, consts, compute, indexed = (
            ops.get_fn("_complex_to_bool"),
            (),
            torch.bool,
            False,
        )
    else:
        component = target.dtype.is_complex
        word = (
            torch.float32
            if target.dtype is torch.complex64
            else torch.float64
            if component
            else target.dtype
        )
        output = _storage_view(
            target, torch.int8 if target.dtype is torch.bool else word
        )
        imaginary_zero = component and not src.dtype.is_complex
        if zero:
            source = output
        elif src.dtype.is_complex:
            source_word = (
                torch.float32 if src.dtype is torch.complex64 else torch.float64
            )
            source = _storage_view(src, source_word)
            if not component:
                source = source.select(-1, 0)
        else:
            source = _storage_view(src, torch.int8 if source_bool else src.dtype)
            if component:
                source = source.unsqueeze(-1).expand(*source.shape, 2)
        compute = _copy_intermediate(source.dtype, word)
        function = ops.copy_function(
            dt.torch2cute[word], dt.torch2cute[compute], source_bool, component
        )
        input_flags = negative_in | (2 if src.dtype.is_complex and conjugate else 0)
        consts = (dt.Int32(input_flags), dt.Int32(negative_out), dt.Int32(zero))
        if component:
            consts += (dt.Int32(conjugate), dt.Int32(imaginary_zero))
        inputs, indexed = [source], component
    K.run(
        function,
        (aten_name,),
        len(inputs),
        1,
        consts,
        dt.torch2cute[compute],
        inputs,
        (output.dtype,),
        out=[output],
        with_index=indexed,
        input_casts=tuple(t.dtype for t in inputs),
        result_dtypes=(compute,),
    )
    return original


def _to_copy_cond(
    x: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | str | None = None,
    pin_memory: bool | None = None,
    non_blocking: bool = False,
    memory_format: torch.memory_format | None = None,
    **kw: Any,
) -> bool:
    # Layout, device and pinning changes use ATen.
    if kw or layout not in (None, torch.strided) or pin_memory:
        return False
    if device is not None:
        requested = torch.device(device)
        if requested.type == "cuda" and requested.index is None:
            requested = torch.device("cuda", torch.cuda.current_device())
        if requested != x.device:
            return False
    dst = x.dtype if dtype is None else dtype
    return _conv_serveable(x, dst)


def _to_copy_impl(
    x: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    memory_format: torch.memory_format | None = None,
    **kw: Any,
) -> torch.Tensor:
    dst = x.dtype if dtype is None else dtype
    out = torch.empty_like(
        x,
        dtype=dst,
        memory_format=torch.preserve_format if memory_format is None else memory_format,
    )
    with torch.cuda.device(x.device):
        return _run_conversion("_to_copy", x, out)


def _transpose_source_serveable(
    src: torch.Tensor, quantized: bool, *, check_dense: bool = True
) -> bool:
    if not (
        src.layout is torch.strided
        and src.is_quantized == quantized
        and (quantized or src.dtype in _TRANSPOSE_DTYPES)
        and src.ndim >= 2
        and not src.is_contiguous()
        and (not check_dense or is_non_overlapping_and_dense_or_false(src))
        and src.numel() > 0
        and src.element_size() in (1, 2, 4, 8, 16)
        and not src.is_neg()
        and not src.is_conj()
        and not src._is_zerotensor()
        and not cap.is_traced(src)
        and cap.device_ok(src, _ARCH_MAJORS, capabilities=_CAPABILITIES)
        and cap.on_current_device(src)
    ):
        return False
    if quantized and (
        src.dtype
        not in (
            torch.qint8,
            torch.quint8,
            torch.qint32,
            torch.quint4x2,
            torch.quint2x4,
        )
        or src.qscheme() != torch.per_tensor_affine
    ):
        return False
    if src.dtype in (torch.quint4x2, torch.quint2x4):
        pack = 2 if src.dtype is torch.quint4x2 else 4
        if src.storage_offset() % pack:
            return False
    return True


def _transpose_source_spec(
    src: torch.Tensor, *, quantized: bool = False
) -> TransposeSpec | None:
    if not _transpose_source_serveable(src, quantized):
        return None
    itemsize = src.element_size()
    shape = tuple(src.shape)
    for dim0 in range(src.ndim):
        for dim1 in range(dim0 + 1, src.ndim):
            base_shape = list(shape)
            base_shape[dim0], base_shape[dim1] = (
                base_shape[dim1],
                base_shape[dim0],
            )
            expected = list(make_contiguous_strides_for(base_shape))
            expected[dim0], expected[dim1] = expected[dim1], expected[dim0]
            if tuple(expected) != src.stride():
                continue
            outer = math.prod(shape[:dim0])
            b = shape[dim0]
            middle = math.prod(shape[dim0 + 1 : dim1])
            a = shape[dim1]
            inner = math.prod(shape[dim1 + 1 :])
            spec = outer, b, middle, a, inner, itemsize
            return spec if TC.indexing_supported(src, None, spec) else None
    return None


_TRANSPOSE_SPECS: dict[CacheKey, TransposeSpec | None] = {}
_TRANSPOSE_SPECS_LOCK = threading.RLock()


def _transpose_iterator_spec(
    out: torch.Tensor, src: torch.Tensor
) -> TransposeSpec | None:
    key = (src.dtype, tuple(src.shape), src.stride(), out.stride())
    with _TRANSPOSE_SPECS_LOCK:
        if key not in _TRANSPOSE_SPECS:
            _TRANSPOSE_SPECS[key] = _build_transpose_iterator_spec(out, src)
            if len(_TRANSPOSE_SPECS) > POINTWISE_HOST_CACHE_LIMIT:
                _TRANSPOSE_SPECS.pop(next(iter(_TRANSPOSE_SPECS)))
        return _TRANSPOSE_SPECS[key]


def _build_transpose_iterator_spec(
    out: torch.Tensor, src: torch.Tensor
) -> TransposeSpec | None:
    try:
        # Only geometry is needed; const inputs preserve COW storage.
        iterator = TensorIterator(
            const_inputs=[out, src],
            resize_outputs=False,
            check_all_same_dtype=False,
            check_all_same_device=False,
        )
    except RuntimeError:
        return None
    if iterator.ndim < 2:
        return None

    # Fastest-first groups are (inner, a, middle, b, outer); source swaps a and b.
    shape = iterator.shape
    out_strides = iterator.strides(0)
    src_strides = iterator.strides(1)
    stride = src.element_size()
    for dim in range(iterator.ndim):
        if out_strides[dim] != stride:
            return None
        stride *= shape[dim]

    order = sorted(range(iterator.ndim), key=src_strides.__getitem__)
    stride = src.element_size()
    for dim in order:
        if src_strides[dim] != stride:
            return None
        stride *= shape[dim]
    moved = [dim for dim, source_dim in enumerate(order) if dim != source_dim]
    if len(moved) != 2:
        return None
    dim0, dim1 = moved
    if order[dim0] != dim1 or order[dim1] != dim0:
        return None

    inner = math.prod(shape[:dim0])
    a = shape[dim0]
    middle = math.prod(shape[dim0 + 1 : dim1])
    b = shape[dim1]
    outer = math.prod(shape[dim1 + 1 :])
    return outer, b, middle, a, inner, src.element_size()


def _transpose_copy_plan(
    out: torch.Tensor, src: torch.Tensor, *, quantized: bool = False
) -> tuple[TransposeSpec, TC._Plan] | None:
    if not (
        out.layout is torch.strided
        and not out._is_zerotensor()
        and out.is_quantized == quantized
        and out.ndim == src.ndim
        and out.shape == src.shape
        and out.dtype == src.dtype
        and out.device == src.device
        and out.is_contiguous()
        and not out.is_neg()
        and not out.is_conj()
        and not cap.is_traced(out)
        and not torch._C._is_alias_of(out, src)
    ):
        return None
    if not _transpose_source_serveable(src, quantized, check_dense=False):
        return None
    if quantized and (
        out.qscheme() != src.qscheme()
        or out.q_scale() != src.q_scale()
        or out.q_zero_point() != src.q_zero_point()
    ):
        return None
    if out.dtype in (torch.quint4x2, torch.quint2x4):
        pack = 2 if out.dtype is torch.quint4x2 else 4
        if out.storage_offset() % pack:
            return None
    if src.ndim == 2 and src.stride() == (1, src.shape[0]):
        spec = (1, src.shape[0], 1, src.shape[1], 1, src.element_size())
    else:
        spec = _transpose_iterator_spec(out, src)
        if spec is None:
            return None
    return spec, TC._plan(src, out, spec)


def _same_copy_data(out: torch.Tensor, src: torch.Tensor) -> bool:
    return bool(
        out is src
        or (
            torch._C._is_alias_of(out, src)
            and out.storage_offset() == src.storage_offset()
            and out.shape == src.shape
            and out.stride() == src.stride()
            and out.dtype == src.dtype
            and out.is_neg() == src.is_neg()
            and out.is_conj() == src.is_conj()
        )
    )


def _copy_cond(
    self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False
) -> bool:
    if cap.is_traced(self) or not cap.device_ok(
        self, _ARCH_MAJORS, capabilities=_CAPABILITIES
    ):
        return False
    if (
        not isinstance(src, torch.Tensor)
        or src.device != self.device
        or src.layout is not torch.strided
        or self.layout is not torch.strided
    ):
        return False
    same = src.dtype == self.dtype and src.dtype in _TRANSPOSE_DTYPES
    if not (same or _conv_serveable(src, self.dtype)):
        return False
    if self._is_zerotensor():
        return False
    if src._is_zerotensor() or _same_copy_data(self, src):
        return True
    try:
        shape = torch.broadcast_shapes(self.shape, src.shape)
    except RuntimeError:
        return False
    if tuple(shape) != tuple(self.shape):
        return False
    torch._C._assert_tensor_overlap(self, [src])
    return True


def _copy_impl(
    self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False
) -> torch.Tensor:
    with torch.cuda.device(self.device):
        if self._is_zerotensor():
            raise RuntimeError(
                "ZeroTensors are immutable. Please materialize the tensor using `.clone()`, "
                "if you want a mutable zero tensor."
            )
        if _same_copy_data(self, src):
            return self
        planned = _transpose_copy_plan(self, src)
        if planned is not None:
            spec, plan = planned
            if TC.indexing_supported(src, self, spec, plan=plan):
                return TC.run(src, self, spec, plan=plan)
        return _run_conversion("copy_", src, self)


def _quantized_copy_cond(
    self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False
) -> bool:
    if not isinstance(src, torch.Tensor) or src.device != self.device:
        return False
    planned = _transpose_copy_plan(self, src, quantized=True)
    if planned is None:
        return False
    spec, plan = planned
    return TC.indexing_supported(src, self, spec, plan=plan)


def _quantized_copy_impl(
    self: torch.Tensor, src: torch.Tensor, non_blocking: bool = False
) -> torch.Tensor:
    planned = _transpose_copy_plan(self, src, quantized=True)
    if planned is None:
        raise AssertionError("quantized transpose copy no longer matches")
    spec, plan = planned
    return TC.run(src, self, spec, plan=plan)


def _quantized_clone_cond(
    self: torch.Tensor, *, memory_format: torch.memory_format | None = None
) -> bool:
    return (
        memory_format is torch.contiguous_format
        and _transpose_source_spec(self, quantized=True) is not None
    )


def _quantized_clone_impl(
    self: torch.Tensor, *, memory_format: torch.memory_format | None = None
) -> torch.Tensor:
    out = torch.empty_like(self, memory_format=torch.contiguous_format)
    spec = _transpose_source_spec(self, quantized=True)
    if spec is None:
        raise AssertionError("quantized transpose clone no longer matches")
    return TC.run(self, out, spec)


_FILL_DTYPES = _SUPPORTED + _INT_DTYPES


def _fill_cond(self: torch.Tensor, value: Number) -> bool:
    if isinstance(value, complex):
        return False
    valid = (
        isinstance(self, torch.Tensor)
        and self.dtype in _FILL_DTYPES
        and self.numel() > 0
        and can_use_32bit_indexing(self)
        and not self.is_neg()
        and not self.is_conj()
        and not cap.is_traced(self)
        and cap.device_ok(self, _ARCH_MAJORS, capabilities=_CAPABILITIES)
        and cap.on_current_device(self)
    )
    if not valid:
        return False
    try:
        check_scalar(value, self.dtype)
    except (OverflowError, ValueError):
        return False
    return True


def _fill_impl(self: torch.Tensor, value: Number) -> torch.Tensor:
    compute = self.dtype
    if compute in (torch.float16, torch.bfloat16):
        if isinstance(value, (int, float)):
            value = round_float(value, compute)
        compute = torch.float32
    # Match native Scalar conversion before boxing at launch precision.
    K.run(
        ops.get_fn("_fill"),
        ("fill_",),
        0,
        1,
        (dt.scalar_arg(value, compute),),
        dt.torch2cute[compute],
        [],
        (self.dtype,),
        out=[self],
    )
    return self


def _zero_cond(self: torch.Tensor) -> bool:
    return _fill_cond(self, 0)


def _zero_impl(self: torch.Tensor) -> torch.Tensor:
    return _fill_impl(self, 0)


_RANGE_DTYPES = _SUPPORTED + _INT_DTYPES


def _range_out_serveable(out: torch.Tensor | None) -> bool:
    if not (
        isinstance(out, torch.Tensor)
        and out.dtype in _RANGE_DTYPES
        and out.numel() > 0
        and can_use_32bit_indexing(out)
        and not out.is_neg()
        and not out.is_conj()
        and not cap.is_traced(out)
        and cap.device_ok(out, _ARCH_MAJORS, capabilities=_CAPABILITIES)
        and cap.on_current_device(out)
    ):
        return False
    # Match TensorIterator's rejection of definite internal overlap.
    return torch._debug_has_internal_overlap(out) != 1


def _range_compute(dtype: torch.dtype) -> torch.dtype:
    if dtype in _INT_DTYPES:
        return torch.int64
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _arange_out_cond(
    start: Number, end: Number, step: Number = 1, *, out: torch.Tensor | None = None
) -> bool:
    if (
        isinstance(start, complex)
        or isinstance(end, complex)
        or isinstance(step, complex)
    ):
        return False
    if out is None or not _range_out_serveable(out):
        return False
    if not all(math.isfinite(s) for s in (start, end, step)) or step == 0:
        return False
    try:
        compute = _range_compute(out.dtype)
        check_scalar(start, compute)
        check_scalar(step, compute)
    except (OverflowError, ValueError):
        return False
    if (step > 0 and end < start) or (step < 0 and end > start):
        return False
    if out.dtype is torch.int64 and all(type(s) is int for s in (start, end, step)):
        try:
            # Preserve native fallback when its Int64 count intermediates overflow.
            distance = end - start
            numerator = distance + step
            sign = 1 if step > 0 else -1
            for value in (end, distance, numerator, numerator - sign):
                check_scalar(value, compute)
        except (OverflowError, ValueError):
            return False
        count = -((start - end) // step)
    else:
        ratio = (float(end) - float(start)) / float(step)
        if not math.isfinite(ratio):
            return False
        count = math.ceil(ratio)
    return out.numel() == count


def _arange_out_impl(
    start: Number, end: Number, step: Number = 1, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    # Optional out mirrors the schema; admission requires a tensor.
    if out is None:
        raise AssertionError("arange.start_out requires an out tensor")
    compute = _range_compute(out.dtype)
    ct = dt.torch2cute[compute]
    K.run(
        ops.get_fn("_arange"),
        ("arange.start_out",),
        0,
        1,
        (dt.scalar_arg(start, compute), dt.scalar_arg(step, compute)),
        ct,
        [],
        (out.dtype,),
        out=[out],
        with_index=True,
    )
    return out


def _linspace_out_cond(
    start: Number, end: Number, steps: int, *, out: torch.Tensor | None = None
) -> bool:
    if isinstance(start, complex) or isinstance(end, complex):
        return False
    # ATen handles steps 0/1 as empty/fill special cases.
    if not isinstance(steps, int) or steps < 2:
        return False
    if out is None or not _range_out_serveable(out) or out.numel() != steps:
        return False
    if out.dtype.is_floating_point:
        try:
            round_float(float(start), out.dtype)
            round_float(float(end), out.dtype)
        except (OverflowError, ValueError):
            return False
    else:
        limits = torch.iinfo(out.dtype)
        if not all(limits.min <= s <= limits.max for s in (start, end)):
            return False
    return True


def _linspace_out_impl(
    start: bool | int | float,
    end: bool | int | float,
    steps: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    # Integer endpoints truncate as in ATen; narrow floats compute in FP32.
    if out is None:
        raise AssertionError("linspace.out requires an out tensor")
    if not out.dtype.is_floating_point:
        start, end = int(start), int(end)
    compute = (
        out.dtype if out.dtype in (torch.float32, torch.float64) else torch.float32
    )
    ct = dt.torch2cute[compute]
    storage = out.dtype if out.dtype.is_floating_point else torch.float32
    start, end = round_float(start, storage), round_float(end, storage)
    step = f32(end - start) if compute is torch.float32 else end - start
    denominator = round_float(float(steps - 1), compute)
    step = round_float(step / denominator, compute)
    K.run(
        ops.get_fn("_linspace"),
        ("linspace.out",),
        0,
        1,
        # Keep index distances integral until subtraction to avoid float rounding.
        (ct(start), ct(end), ct(step), dt.Int64(steps // 2), dt.Int64(steps - 1)),
        ct,
        [],
        (out.dtype,),
        out=[out],
        with_index=True,
    )
    return out


def register_pointwise_overrides() -> None:
    for row in POINTWISE_DEF_TABLE:
        for variant in POINTWISE_VARIANTS:
            if row.skip_out_variant and variant == "out":
                continue
            aten_name = variant_aten_name(row.aten, variant)
            if aten_name is None:
                continue
            cu.register_op_override(
                "aten",
                aten_name,
                "CUDA",
                cond=_make_cond(row, variant),
                impl=_make_impl(row, variant),
            )
    cu.register_op_override(
        "aten", "_to_copy", "CUDA", cond=_to_copy_cond, impl=_to_copy_impl
    )
    cu.register_op_override("aten", "copy_", "CUDA", cond=_copy_cond, impl=_copy_impl)
    cu.register_op_override(
        "aten",
        "copy_",
        "QuantizedCUDA",
        cond=_quantized_copy_cond,
        impl=_quantized_copy_impl,
    )
    cu.register_op_override(
        "aten",
        "clone",
        "QuantizedCUDA",
        cond=_quantized_clone_cond,
        impl=_quantized_clone_impl,
    )
    cu.register_op_override(
        "aten", "fill_.Scalar", "CUDA", cond=_fill_cond, impl=_fill_impl
    )
    cu.register_op_override("aten", "zero_", "CUDA", cond=_zero_cond, impl=_zero_impl)
    cu.register_op_override(
        "aten", "arange.start_out", "CUDA", cond=_arange_out_cond, impl=_arange_out_impl
    )
    cu.register_op_override(
        "aten", "linspace.out", "CUDA", cond=_linspace_out_cond, impl=_linspace_out_impl
    )
