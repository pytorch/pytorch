import math
from collections.abc import Sequence
from dataclasses import dataclass, field, InitVar
from threading import RLock
from typing import Any, get_args, NamedTuple, TYPE_CHECKING

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import const_expr

import torch
from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND as PromotionKind,
    get_computation_dtype,
    is_non_overlapping_and_dense_or_false,
    make_contiguous_strides_for,
)

from ...cutedsl import hw_caps as _hw, launch as _L, math as _math
from ...cutedsl.config import (
    POINTWISE_ARCH_MAJORS,
    POINTWISE_HOST_CACHE_LIMIT,
    POINTWISE_PADDED_TMA_MIN,
    pointwise_preset_name,
    pointwise_presets,
    POINTWISE_REFERENCE_LANES as _B200_DEVICE_LANES,
    POINTWISE_TMA_SHAPES,
)
from ...cutedsl.dtypes import cpu_scalar_arg, cpu_scalar_value, cute2torch, torch2cute
from ...cutedsl.iteration import (
    ITERATION_DIMS as _ITERATION_DIMS,
    iteration_offsets,
    iteration_view,
)
from ...cutedsl.plan_cache import cached_plan
from ...cutedsl.types import Index, MathFn, MathResult, NumericType, Scalar
from ...utils.capability import is_traced
from ...utils.device import check_current
from ...utils.tensor import can_use_32bit_indexing, const_data_ptr
from ._types import CacheKey, DTypes, Load, Path, RowGap, Shape
from .layout import (
    iteration_chunks,
    iteration_layout,
    IterationLayout,
    tma_layout,
    TMA_SMEM_ALIGNMENT,
    TMA_STAGES,
    TMA_TILE,
    TmaLayout,
)
from .signature import _native_dtypes, inspect_functor, resolve_type


if TYPE_CHECKING:
    from tvm_ffi import Function  # pyrefly: ignore[missing-import]


_VEC_BITS = 128
_PLAN: dict[CacheKey, "_Plan"] = {}
_KERNELS: dict[CacheKey, "Function"] = {}
_PLAN_LOCK = RLock()


class _PointwiseConfig(NamedTuple):
    block: int = 256
    work_per_thread: int = 1
    vec_bits: int = 128


def _choose_config(
    numel: int,
    compute_bits: int,
    hw: _hw.HWCaps | None = None,
    nin: int = 1,
    storage_bits: int | None = None,
    bool_output: bool = False,
    *,
    op: str = "",
    dtype: str = "",
    rowgap: bool = False,
) -> "_PointwiseConfig":
    """Select an operator/dtype preset using device-scaled size thresholds."""
    fill = 1.0
    if hw is not None:
        fill = hw.sm_count * hw.max_threads_per_sm / _B200_DEVICE_LANES
    presets = pointwise_presets(
        op,
        compute_bits,
        max(storage_bits or compute_bits, 32)
        if bool_output
        else storage_bits or compute_bits,
        nin,
        dtype=dtype,
        rowgap=rowgap,
    )
    _, work_per_thread, bits = next(
        p for p in reversed(presets) if numel >= p[0] * fill
    )
    return _PointwiseConfig(work_per_thread=work_per_thread, vec_bits=bits)


def _vec_width(storage_bits: int, vec_bits: int = _VEC_BITS) -> int:
    return max(vec_bits // storage_bits, 1)


@cute.jit
def _block_base(bid: Index, tid: Index, tile: cutlass.Constexpr) -> Index:
    # Power-of-two tiles round a supported count to at most 2**31.
    if const_expr(0 < tile <= 2**31 and tile & (tile - 1) == 0):
        return bid * tile + tid
    return cutlass.Int64(bid) * tile + tid


@dataclass
class _PointwiseOp:
    fn: MathFn
    nin: int
    nout: int
    nconsts: int
    compute: InitVar[NumericType]
    out_types: Sequence[NumericType]
    input_types: Sequence[NumericType] = ()
    host_scalars: tuple[bool, ...] = ()
    result_types: Sequence[NumericType] = ()
    argument_types: Sequence[NumericType] = field(init=False)
    output_arguments: tuple[bool, ...] = field(init=False)

    def __post_init__(self, compute: NumericType) -> None:
        self._init_types(compute, start=0)

    def _init_types(self, compute: NumericType, *, start: int) -> None:
        self.input_types = tuple(self.input_types or (compute,) * self.nin)
        annotations, _ = inspect_functor(self.fn)
        self.argument_types = tuple(
            torch2cute[
                resolve_type(
                    a,
                    cute2torch[t],
                    get_computation_dtype(cute2torch[t]),
                    cute2torch[self.out_types[0]],
                )
            ]
            for a, t in zip(annotations[start : start + self.nin], self.input_types)
        )
        self.output_arguments = tuple(
            get_args(a)[1:] == ("output",)
            for a in annotations[start : start + self.nin]
        )
        self.host_scalars = self.host_scalars or (False,) * self.nin
        self.result_types = tuple(self.result_types or self.out_types)

    @cute.jit
    def _evaluate(self, vals: tuple[Scalar, ...], consts: Any) -> MathResult:
        if const_expr(self.nconsts == 0):
            return self.fn(*vals)
        return self.fn(*vals, *consts[: self.nconsts])

    @cute.jit
    def _convert(self, k: int, value: Any) -> Scalar:
        expected = self.argument_types[k]
        storage = self.input_types[k]
        if const_expr(isinstance(value, tuple)):
            value = cpu_scalar_value(value[0], value[1], storage)
        if const_expr(value.__class__ is not storage):
            value = _math.storage_cast(value, storage)
        return (
            value
            if const_expr(value.__class__ is expected)
            else _math.storage_cast(value, expected)
        )

    @cute.jit
    def _cast_result(self, k: int, value: Scalar) -> Scalar:
        result = self.result_types[k]
        output = self.out_types[k]
        if const_expr(value.__class__ is not result):
            value = _math.storage_cast(value, result)
        return (
            value
            if const_expr(value.__class__ is output)
            else _math.storage_cast(value, output)
        )

    @cute.jit
    def _compute_store(
        self,
        regs: list[cute.Tensor],
        outputs: list[cute.Tensor],
        index: Any,
        consts: Any,
    ) -> None:
        dsts = [outputs[j][index] for j in range(self.nout)]
        outs = [cute.make_rmem_tensor_like(dst) for dst in dsts]
        for e in cutlass.range_constexpr(cute.size(dsts[0])):
            vals = tuple(
                self._convert(k, regs[k][e]) for k in range(const_expr(self.nin))
            )
            res = self._evaluate(vals, consts)
            if const_expr(self.nout == 1):
                outs[0][e] = self._cast_result(0, res)
            else:
                for j in cutlass.range_constexpr(self.nout):
                    outs[j][e] = self._cast_result(j, res[j])
        for j in cutlass.range_constexpr(self.nout):
            cute.autovec_copy(outs[j], dsts[j])


@dataclass
class _ElementwiseVec(_PointwiseOp):
    block: int = 256
    vectors_per_thread: int = 1
    vector: int = 1
    scalar_inputs: tuple[bool, ...] = ()

    def __post_init__(self, compute: NumericType) -> None:
        super().__post_init__(compute)
        self.scalar_inputs = self.scalar_inputs or (False,) * self.nin

    @cute.jit
    def __call__(
        self, mIns: Any, mOuts: list[cute.Tensor], consts: Any, stream: cuda.CUstream
    ) -> None:
        outs = [cute.group_modes(t, 0, cute.rank(t) - 1) for t in mOuts]
        ins = None
        if const_expr(self.nin > 0):
            ins = [
                t if self.scalar_inputs[k] else cute.group_modes(t, 0, cute.rank(t) - 1)
                for k, t in enumerate(mIns)
            ]
        nvec = cute.size(outs[0].shape[0])
        tile = const_expr(self.block * self.vectors_per_thread)
        self.kernel(ins, outs, consts, nvec).launch(
            grid=[cute.ceil_div(nvec, tile), 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, mIns: Any, mOuts: list[cute.Tensor], consts: Any, nvec: cutlass.Int32
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        base = _block_base(block, tid, const_expr(self.block * self.vectors_per_thread))
        scalar_regs = []
        for k in cutlass.range_constexpr(self.nin):
            if const_expr(self.scalar_inputs[k]):
                values = cute.make_rmem_tensor((self.vector,), self.argument_types[k])
                values.fill(
                    self._convert(k, mIns[k] if self.host_scalars[k] else mIns[k][0])
                )
                scalar_regs.append(values)
            else:
                scalar_regs.append(None)
        regs = [
            [
                scalar_regs[k]
                if self.scalar_inputs[k]
                else cute.make_rmem_tensor((self.vector,), mIns[k].element_type)
                for k in range(const_expr(self.nin))
            ]
            for _ in range(const_expr(self.vectors_per_thread))
        ]
        for p in cutlass.range_constexpr(self.vectors_per_thread):
            i = base + p * const_expr(self.block)
            if i < nvec:
                for k in cutlass.range_constexpr(self.nin):
                    if const_expr(not self.scalar_inputs[k]):
                        cute.autovec_copy(mIns[k][i, None], regs[p][k])
        for p in cutlass.range_constexpr(self.vectors_per_thread):
            i = base + p * const_expr(self.block)
            if i < nvec:
                self._compute_store(regs[p], mOuts, (i, None), consts)


@dataclass
class _ElementwiseStrided(_PointwiseOp):
    block: int = 256
    elements_per_thread: int = 1
    with_index: bool = False

    def __post_init__(self, compute: NumericType) -> None:
        self._init_types(compute, start=int(self.with_index))

    @cute.jit
    def __call__(
        self,
        mIns: Any,
        mOuts: list[cute.Tensor],
        consts: Any,
        rank: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        n = cute.size(mOuts[0])
        tile = const_expr(self.block * self.elements_per_thread)
        divisors = [
            cute.fast_divmod_create_divisor_v2(mOuts[0].shape[d])
            for d in range(_ITERATION_DIMS - 1)
        ]
        self.kernel(mIns, mOuts, consts, n, rank, divisors).launch(
            grid=[cute.ceil_div(n, tile), 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
        )

    @cute.jit
    def _load_input(self, k: int, operand: Any, offset: Index, consts: Any) -> Scalar:
        if const_expr(self.host_scalars[k]):
            return operand
        view = cute.make_tensor(operand.iterator + offset, cute.make_layout(1))
        # Retain storage signedness before promoting a scalar load.
        return operand.element_type(view[0])

    @cute.jit
    def _store_output(
        self, operand: cute.Tensor, offset: Index, value: Scalar, consts: Any
    ) -> None:
        target = cute.make_tensor(operand.iterator + offset, cute.make_layout(1))
        target[0] = value

    @cute.kernel
    def kernel(
        self,
        mIns: Any,
        mOuts: list[cute.Tensor],
        consts: Any,
        n: cutlass.Int32,
        rank: cutlass.Int32,
        divisors: Any,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        block = const_expr(self.block)
        base = _block_base(bidx, tidx, const_expr(block * self.elements_per_thread))
        operands = [mIns[k] for k in range(self.nin)] + mOuts
        for p in cutlass.range_constexpr(self.elements_per_thread):
            i = base + p * block
            if i < n:
                offsets = iteration_offsets(
                    operands,
                    divisors,
                    rank,
                    cutlass.Int32(i),
                    [cutlass.Int32(0) for _ in range(self.nin + self.nout)],
                )
                values = []
                for k in cutlass.range_constexpr(self.nin):
                    value = self._load_input(k, mIns[k], offsets[k], consts)
                    values.append(self._convert(k, value))
                vals = tuple(values)
                # Indexed formulas use the original linear order preserved by TI.
                if const_expr(self.with_index):
                    origin, strides, logical_strides = consts[-1]
                    logical = cutlass.Int64(i)
                    if origin >= 0:
                        rest = origin + cutlass.Int64(offsets[self.nin])
                        logical = cutlass.Int64(0)
                        for d in cutlass.range_constexpr(_INDEX_DIMS):
                            if strides[d] > 0:
                                coord = rest // strides[d]
                                rest = rest % strides[d]
                                logical += coord * logical_strides[d]
                    vals = (logical, *vals)
                    outs = self._evaluate(vals, consts[:-1])
                else:
                    outs = self._evaluate(vals, consts)
                for j in cutlass.range_constexpr(self.nout):
                    result = outs if const_expr(self.nout == 1) else outs[j]
                    self._store_output(
                        mOuts[j],
                        offsets[self.nin + j],
                        self._cast_result(j, result),
                        consts,
                    )


_VEC_OUT_DTYPES = (
    torch.bool,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int32,
    torch.int64,
    torch.int8,  # Also backs the bool view.
    torch.int16,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)

_INDEX_DIMS = 64


def _fake_iteration(dtype: NumericType, *, align: int | None = None) -> cute.Tensor:
    return cute.runtime.make_fake_tensor(
        dtype,
        tuple(cute.sym_int32() for _ in range(_ITERATION_DIMS)),
        stride=tuple(cute.sym_int64() for _ in range(_ITERATION_DIMS)),
        assumed_align=align or max(dtype.width // 8, 1),
    )


def _iteration_view(
    tensor: torch.Tensor, layout: IterationLayout, index: int
) -> torch.Tensor:
    return iteration_view(tensor, layout.shape, layout.strides[index], _ITERATION_DIMS)


def _vec_ok(
    inputs: Sequence[torch.Tensor],
    shape: Shape,
    out_dtypes: DTypes,
    V: int,
    out_ref: torch.Tensor | None = None,
) -> bool:
    if any(d not in _VEC_OUT_DTYPES for d in out_dtypes):
        return False
    if out_ref is not None and not _is_16b_aligned(out_ref):
        return False
    numel = math.prod(shape)
    if numel == 0 or numel % V != 0:
        return False
    probes = (
        [t for t in inputs if t.numel() != 1]
        if inputs
        else ([out_ref] if out_ref is not None else [])
    )
    if not probes:
        return False
    if not all(_is_16b_aligned(t) for t in probes):
        return False
    if any(tuple(t.shape) != tuple(shape) for t in probes):
        return False
    if all(t.is_contiguous() for t in probes):
        return out_ref is None or out_ref.is_contiguous()
    return (
        out_ref is not None
        and out_ref.stride() == probes[0].stride()
        and all(
            t.stride() == probes[0].stride()
            and is_non_overlapping_and_dense_or_false(t)
            for t in probes
        )
    )


def _is_16b_aligned(t: torch.Tensor) -> bool:
    return const_data_ptr(t) % 16 == 0


def _view_vec(t: torch.Tensor, V: int) -> torch.Tensor:
    return t.as_strided((t.numel() // V, V), (V, 1))


def _fake_vec(dtype: NumericType, V: int) -> cute.Tensor:
    # Symbolic counts reuse kernels; match operand views in layout and alignment.
    return _L.fake_compact(dtype, (_L.sym(), V), stride_order=(1, 0), align=16)


def _view_rowvec(
    t: torch.Tensor, rows: int, run: int, row_step: int, V: int
) -> torch.Tensor:
    # Group chunks before rows so linear indexing advances along each dense run.
    return t.as_strided((run // V, rows, V), (V, row_step, 1))


def _fake_rowvec(dtype: NumericType, V: int) -> cute.Tensor:
    return cute.runtime.make_fake_tensor(
        dtype,
        (_L.sym(), _L.sym(), V),
        stride=(V, cute.sym_int64(divisibility=V), 1),
        assumed_align=16,
    )


def _rowvec_ok(
    inputs: Sequence[torch.Tensor],
    shape: Shape,
    out_dtypes: DTypes,
    V: int,
    layout: IterationLayout,
) -> RowGap | None:
    if not inputs:
        return None
    if any(d not in _VEC_OUT_DTYPES for d in out_dtypes):
        return None
    if any(tuple(t.shape) != tuple(shape) for t in inputs):
        return None
    if not all(_is_16b_aligned(t) for t in inputs):
        return None
    if len(layout.shape) != 2:
        return None
    run, rows = layout.shape
    stride = layout.strides[len(out_dtypes)]
    if run % V or stride[0] != 1 or stride[1] <= run or stride[1] % V:
        return None
    return (
        (rows, run, stride[1])
        if all(s == stride for s in layout.strides[len(out_dtypes) :])
        else None
    )


class _Plan(NamedTuple):
    path: Path
    shape: Shape
    V: int
    out_dtypes: DTypes
    fn: "Function"
    rowgap: RowGap | None = None
    tma: TmaLayout | None = None
    iteration: IterationLayout | None = None


def tma_eligible(
    inputs: Sequence[torch.Tensor],
    shape: Shape,
    dtype: torch.dtype,
    target: torch.Tensor | None = None,
    *,
    force: bool = False,
    out_strides: Shape | None = None,
) -> TmaLayout | None:
    """Classify caller-validated CUDA operands and supplied output metadata."""
    tensors = [t for t in inputs if t.numel() != 1]
    if not tensors or len(shape) < 1:
        return None
    ref = tensors[0]
    storage = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
    )
    if ref.dtype not in storage or dtype not in (*storage, torch.bool):
        return None
    if any(
        t.device != ref.device
        or (t.numel() != 1 and (t.dtype != ref.dtype or tuple(t.shape) != shape))
        for t in inputs
    ):
        return None
    hw = _hw.caps(ref.device)
    if hw.cc[0] not in POINTWISE_ARCH_MAJORS:
        return None
    if target is not None and (
        tuple(target.shape) != shape
        or target.dtype != dtype
        or target.device != ref.device
        or target.is_neg()
        or target.is_conj()
        or any(torch._C._is_alias_of(target, t) for t in inputs)
    ):
        return None
    layout = tma_layout(
        tuple((t.dtype, tuple(t.shape), t.stride()) for t in inputs),
        shape,
        dtype,
        target.stride()
        if target is not None
        else out_strides
        if out_strides is not None
        else make_contiguous_strides_for(shape),
    )
    if layout is None:
        return None
    # Keep the threshold for padded shapes without an AOT specialization.
    if (
        not force
        and not any(layout.transposed)
        and shape not in POINTWISE_TMA_SHAPES
        and math.prod(shape) < POINTWISE_PADDED_TMA_MIN
    ):
        return None
    if any(
        orientation is not None and const_data_ptr(t) % (128 if orientation else 16)
        for t, orientation in zip(inputs, layout.transposed)
    ) or (target is not None and not _is_16b_aligned(target)):
        return None
    ntma = sum(t is not None for t in layout.transposed)
    smem = ntma * (TMA_STAGES * TMA_TILE**2 * ref.element_size() + TMA_SMEM_ALIGNMENT)
    smem += TMA_STAGES * 8
    return layout if smem <= hw.smem_per_block_optin else None


def _validate_operands(
    nin: int,
    nout: int,
    inputs: Sequence[torch.Tensor],
    out_dtypes: DTypes,
    out: Sequence[torch.Tensor] | None,
    input_casts: DTypes | None,
    result_dtypes: DTypes | None,
) -> tuple[torch.Tensor, Shape]:
    if nin != len(inputs):
        raise ValueError("pointwise input count must match nin")
    if nout < 1 or nout != len(out_dtypes):
        raise ValueError("pointwise output dtype count must match positive nout")
    if out is not None and len(out) != nout:
        raise ValueError("pointwise output count must match nout")
    if input_casts is not None and len(input_casts) != nin:
        raise ValueError("pointwise input cast count must match nin")
    if result_dtypes is not None and len(result_dtypes) != nout:
        raise ValueError("pointwise result dtype count must match nout")
    tensors = (*inputs, *(out or ()))
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("pointwise operands and outputs must be tensors")
    if any(t.layout is not torch.strided or t.is_neg() or t.is_conj() for t in tensors):
        raise ValueError(
            "pointwise tensors must be strided without lazy neg/conj views"
        )
    ref = next((t for t in tensors if t.is_cuda), None)
    if ref is None:
        raise ValueError("pointwise run requires a CUDA input or output")
    if any(
        (t.is_cuda and t.device != ref.device)
        or (not t.is_cuda and (t.device.type != "cpu" or t.dim() != 0))
        for t in inputs
    ):
        raise ValueError("pointwise inputs must share a CUDA device or be CPU scalars")
    shape = (
        tuple(torch.broadcast_shapes(*(t.shape for t in inputs)))
        if inputs
        else tuple(ref.shape)
    )
    if out is not None and any(
        tuple(t.shape) != shape or t.dtype != dtype or t.device != ref.device
        for t, dtype in zip(out, out_dtypes)
    ):
        raise ValueError(
            "pointwise outputs must match broadcast shape, dtype and device"
        )
    return ref, shape


def _build_plan(
    fn: MathFn,
    op_name: str,
    nin: int,
    nout: int,
    consts: Sequence[Scalar],
    compute: NumericType,
    inputs: Sequence[torch.Tensor],
    out_dtypes: DTypes,
    block: int | None,
    work_per_thread: int | None,
    vec_bits: int | None,
    load: Load | None,
    out_refs: Sequence[torch.Tensor] | None = None,
    with_index: bool = False,
    input_casts: DTypes | None = None,
    result_dtypes: DTypes | None = None,
    preset: str = "",
) -> _Plan:
    ref, shape = _validate_operands(
        nin, nout, inputs, out_dtypes, out_refs, input_casts, result_dtypes
    )
    if math.prod(shape) > 2**31 - 1 or any(
        not can_use_32bit_indexing(t) for t in (*inputs, *(out_refs or ()))
    ):
        raise ValueError("pointwise plan requires 32-bit counts and element offsets")
    # Device-scaled measured defaults apply unless the caller supplies tuning values.
    try_tma = load != "direct"
    force_tma = load == "tma"
    strided_block = 256 if block is None else block
    strided_elements_per_thread = 1 if work_per_thread is None else work_per_thread
    requested_work_per_thread, requested_vec_bits = work_per_thread, vec_bits
    hw = _hw.caps(ref.device)
    streaming_inputs = [t for t in inputs if t.is_cuda and t.numel() != 1]
    output_bits = max(d.itemsize * 8 for d in out_dtypes)
    storage_bits = max(
        (t.element_size() * 8 for t in streaming_inputs), default=output_bits
    )
    memory_inputs = len(streaming_inputs)
    vector_storage_bits = max(storage_bits, output_bits)
    preset_dtype = streaming_inputs[0].dtype if streaming_inputs else out_dtypes[0]
    preset_name = pointwise_preset_name(preset)
    cfg = _choose_config(
        math.prod(shape),
        compute.width,
        hw,
        memory_inputs,
        vector_storage_bits,
        any(d is torch.bool for d in out_dtypes),
        op=preset_name,
        dtype=str(preset_dtype).removeprefix("torch."),
    )
    block = cfg.block if block is None else block
    work_per_thread = (
        cfg.work_per_thread if work_per_thread is None else work_per_thread
    )
    vec_bits = cfg.vec_bits if vec_bits is None else vec_bits
    out_types = [torch2cute[torch.int8 if d is torch.bool else d] for d in out_dtypes]
    result_types = tuple(torch2cute[d] for d in (result_dtypes or out_dtypes))
    V = _vec_width(vector_storage_bits, vec_bits)
    dev = ref.device
    device_index = ref.get_device()
    seed_outs = (
        list(out_refs)
        if out_refs is not None
        else [torch.empty(shape, device=dev, dtype=d) for d in out_dtypes]
    )
    storage_outs = [
        o.view(torch.int8) if o.dtype is torch.bool else o for o in seed_outs
    ]
    rowgap = None
    iteration = None
    geometry = iteration_layout(list(inputs), seed_outs, with_index=with_index)
    in_dtypes = tuple(t.dtype for t in inputs)
    common = (
        device_index,
        hw.cc,
        fn,
        nin,
        nout,
        tuple(type(c) for c in consts),
        compute,
        tuple(out_dtypes),
        in_dtypes,
        with_index,
        input_casts,
        result_dtypes,
    )
    compute_dtype = cute2torch[compute]
    common_dtype = compute_dtype
    if inputs and input_casts is None:
        common_dtype = _native_dtypes(
            tuple(
                (t.dtype, t.dim() == 0, torch._C._is_wrapped_number(t)) for t in inputs
            ),
            PromotionKind.DEFAULT,
            torch.get_default_dtype(),
        )[0]
        if not common_dtype.is_floating_point and compute_dtype.is_floating_point:
            common_dtype = compute_dtype
    scalar_inputs = tuple(t.numel() == 1 for t in inputs)
    host_scalars = tuple(t.device.type == "cpu" and t.dim() == 0 for t in inputs)
    casts = input_casts or tuple(
        compute_dtype if host else common_dtype for host in host_scalars
    )
    input_types = tuple(torch2cute[d] for d in casts)
    generic_key = common + (input_types, host_scalars)
    common += (input_types, scalar_inputs, host_scalars)
    # Index-aware formulas need the strided path for individual element indices.
    vec1 = not with_index and all(
        _vec_ok(inputs, shape, out_dtypes, V, o) for o in seed_outs
    )
    rg = (
        _rowvec_ok(inputs, shape, out_dtypes, V, geometry)
        if not with_index
        and all(o.is_contiguous() and _is_16b_aligned(o) for o in seed_outs)
        else None
    )
    if rg is not None:
        row_cfg = _choose_config(
            math.prod(shape),
            compute.width,
            hw,
            memory_inputs,
            vector_storage_bits,
            any(d is torch.bool for d in out_dtypes),
            op=preset_name,
            dtype=str(preset_dtype).removeprefix("torch."),
            rowgap=True,
        )
        row_bits = (
            row_cfg.vec_bits if requested_vec_bits is None else requested_vec_bits
        )
        row_v = _vec_width(vector_storage_bits, row_bits)
        if rg[1] % row_v or rg[2] % row_v:
            row_cfg, row_v = _PointwiseConfig(), V
        V = row_v
        work_per_thread = (
            row_cfg.work_per_thread
            if requested_work_per_thread is None
            else requested_work_per_thread
        )
    tma = (
        tma_eligible(inputs, shape, out_dtypes[0], seed_outs[0], force=force_tma)
        if try_tma
        and nout == 1
        and not with_index
        and (
            force_tma
            or (
                not vec1
                and (rg is None or work_per_thread == 1)
                and any(not t.is_contiguous() for t in (*inputs, *seed_outs))
            )
        )
        else None
    )
    if tma is not None:
        from .tma import ElementwiseTma

        storage = next(t.dtype for t in inputs if t.numel() != 1)
        out_type = out_types[0]
        op = ElementwiseTma(
            fn,
            len(consts),
            compute,
            out_type,
            torch2cute[storage],
            tma,
            input_types,
            result_types=result_types,
            adaptive_groups=preset_name == "pow"
            and torch2cute[storage] is cutlass.BFloat16,
        )
        cin, cout = op.fake_args(
            tma, tuple(torch2cute[t.dtype] for t in inputs), dynamic=True
        )
        path = "tma"
        kkey = common + (path, tma.transposed, tma.rows_first, op.adaptive_groups)
    elif vec1 or rg is not None:
        if rg is None:
            cin = [
                input_types[k](1)
                if host_scalars[k]
                else cute.runtime.make_fake_tensor(
                    torch2cute[t.dtype],
                    (1,),
                    stride=(1,),
                    assumed_align=t.element_size(),
                )
                if scalar_inputs[k]
                else _fake_vec(torch2cute[t.dtype], V)
                for k, t in enumerate(inputs)
            ]
            cout = [_fake_vec(torch2cute[o.dtype], V) for o in storage_outs]
        else:
            cin = [_fake_rowvec(torch2cute[t.dtype], V) for t in inputs]
            cout = [_fake_rowvec(torch2cute[o.dtype], V) for o in storage_outs]
            rowgap = rg
        op = _ElementwiseVec(
            fn,
            nin,
            nout,
            len(consts),
            compute,
            out_types,
            input_types,
            host_scalars=host_scalars,
            block=block,
            vectors_per_thread=work_per_thread,
            vector=V,
            scalar_inputs=scalar_inputs,
            result_types=result_types,
        )
        path = "vec"
        kkey = common + (
            path,
            "rowgap" if rg is not None else "dense",
            V,
            block,
            work_per_thread,
        )
    else:
        iteration = geometry
        if len(iteration.shape) > _ITERATION_DIMS:
            raise ValueError("pointwise iterator exceeds 32 coalesced dimensions")
        block, work_per_thread = strided_block, strided_elements_per_thread
        op = _ElementwiseStrided(
            fn,
            nin,
            nout,
            len(consts),
            compute,
            out_types,
            input_types,
            block=block,
            elements_per_thread=work_per_thread,
            with_index=with_index,
            host_scalars=host_scalars,
            result_types=result_types,
        )
        cin = [
            input_types[k](1)
            if host_scalars[k]
            else _fake_iteration(torch2cute[t.dtype])
            for k, t in enumerate(inputs)
        ]
        cout = [_fake_iteration(torch2cute[o.dtype]) for o in storage_outs]
        path = "strided"
        kkey = generic_key + ("strided", block, work_per_thread)
    if input_casts is None:
        # Direct callers can request compute precision above native opmath.
        annotations, _ = inspect_functor(fn)
        start = int(with_index)
        op.argument_types = tuple(
            torch2cute[resolve_type(a, common_dtype, compute_dtype, out_dtypes[0])]
            for a in annotations[start : start + nin]
        )
    seed_consts: list[Any] = [c.__class__(1) for c in consts]
    compile_ins = cin if cin else None
    if with_index:
        seed_consts.append(
            (
                cutlass.Int64(0),
                (cutlass.Int64(1),) * _INDEX_DIMS,
                (cutlass.Int64(1),) * _INDEX_DIMS,
            )
        )
    compile_consts = seed_consts if seed_consts else None
    args = (compile_ins, cout, compile_consts)
    if iteration is not None:
        args += (cutlass.Int32(1),)
    compiled = cached_plan(
        _KERNELS,
        kkey,
        lambda: _L.compile_kernel(op, *args, _L.stream(device_index)),
        op=op_name,
    )
    return _Plan(path, shape, V, tuple(out_dtypes), compiled, rowgap, tma, iteration)


def _logical_index_metadata(
    tensor: torch.Tensor, origin: int
) -> tuple[int, Shape, Shape]:
    logical = make_contiguous_strides_for(tensor.shape)
    axes = sorted(
        (d for d, size in enumerate(tensor.shape) if size > 1),
        key=lambda d: tensor.stride(d),
        reverse=True,
    )
    span = 0
    for d in reversed(axes):
        if tensor.stride(d) <= span:
            raise ValueError(
                "split indexed pointwise outputs require separable strides"
            )
        span += (tensor.shape[d] - 1) * tensor.stride(d)
    padding = (0,) * (_INDEX_DIMS - len(axes))
    return (
        origin,
        tuple(tensor.stride(d) for d in axes) + padding,
        tuple(logical[d] for d in axes) + padding,
    )


def run(
    fn: MathFn,
    key: CacheKey,
    nin: int,
    nout: int,
    consts: Sequence[Scalar],
    compute: NumericType,
    inputs: Sequence[torch.Tensor],
    out_dtypes: DTypes,
    block: int | None = None,
    work_per_thread: int | None = None,
    vec_bits: int | None = None,
    out: Sequence[torch.Tensor] | None = None,
    with_index: bool = False,
    input_casts: DTypes | None = None,
    result_dtypes: DTypes | None = None,
    *,
    load: Load | None = None,
    preset: str = "",
    _index_metadata: tuple[int, Shape, Shape] | None = None,
) -> tuple[torch.Tensor, ...]:
    r"""Run broadcast outputs; callers validate aliases. preset selects tuning independently of key.
    Default casts use common dtype; CPU scalars and promoted integers use compute dtype.
    work_per_thread counts vectors or strided elements; vec_bits sets logical vector bits.
    load=None is automatic, 'direct' disables TMA, and 'tma' requests it with fallback."""
    if load not in (None, "direct", "tma"):
        raise ValueError(f"invalid pointwise load mode: {load!r}")
    ref, shape = _validate_operands(
        nin, nout, inputs, out_dtypes, out, input_casts, result_dtypes
    )
    if any(
        is_traced(t) or (t.is_cuda and t._is_zerotensor() and math.prod(shape) != 0)
        for t in (*inputs, *(out or ()))
    ):
        raise ValueError("pointwise launch requires real tensor storage")
    device = ref.get_device()
    check_current(device)
    if math.prod(shape) == 0:
        if out is not None:
            return tuple(out)
        return tuple(torch.empty(shape, device=ref.device, dtype=d) for d in out_dtypes)
    if math.prod(shape) > 2**31 - 1 or any(
        not can_use_32bit_indexing(t) for t in (*inputs, *(out or ()))
    ):
        outs = (
            list(out)
            if out is not None
            else [torch.empty(shape, device=ref.device, dtype=d) for d in out_dtypes]
        )
        chunks = iteration_chunks(list(inputs), outs, with_index=with_index)
        for chunk in chunks:
            run(
                fn,
                key,
                nin,
                nout,
                consts,
                compute,
                chunk.inputs,
                out_dtypes,
                block,
                work_per_thread,
                vec_bits,
                chunk.outputs,
                with_index,
                input_casts,
                result_dtypes,
                load="direct",
                preset=preset,
                _index_metadata=_logical_index_metadata(outs[0], chunk.output_offset)
                if with_index
                else None,
            )
        return tuple(outs)
    layouts = tuple(
        (
            t.device,
            t.dtype,
            tuple(t.shape),
            t.stride(),
            const_data_ptr(t) % 128 if t.is_cuda else 0,
        )
        for t in (*inputs, *(out or ()))
    )
    aliases = (
        load != "direct"
        and nout == 1
        and not with_index
        and any(torch._C._is_alias_of(o, t) for o in (out or ()) for t in inputs)
    )
    plan_key = (
        device,
        key,
        fn,
        nin,
        nout,
        tuple(type(c) for c in consts),
        compute,
        tuple(out_dtypes),
        with_index,
        block,
        work_per_thread,
        vec_bits,
        load,
        layouts,
        aliases,
        input_casts,
        result_dtypes,
        preset,
    )
    with _PLAN_LOCK:
        plan = cached_plan(
            _PLAN,
            plan_key,
            lambda: _build_plan(
                fn,
                f"aten::{key[0]}",
                nin,
                nout,
                consts,
                compute,
                inputs,
                out_dtypes,
                block,
                work_per_thread,
                vec_bits,
                load,
                out,
                with_index,
                input_casts,
                result_dtypes,
                preset,
            ),
        )
        if len(_PLAN) > POINTWISE_HOST_CACHE_LIMIT:
            _PLAN.pop(next(iter(_PLAN)))
    dev = ref.device
    outs = (
        list(out)
        if out is not None
        else [torch.empty(plan.shape, device=dev, dtype=d) for d in plan.out_dtypes]
    )
    storage_outs = [o.view(torch.int8) if o.dtype is torch.bool else o for o in outs]
    if plan.iteration is not None:
        cin = [
            cpu_scalar_arg(t, input_casts[k] if input_casts else cute2torch[compute])
            if t.device.type == "cpu" and t.dim() == 0
            else _L.read_only(_iteration_view(t, plan.iteration, nout + k))
            for k, t in enumerate(inputs)
        ]
        cout = [
            _iteration_view(t, plan.iteration, k) for k, t in enumerate(storage_outs)
        ]
        launch_consts: list[Any] = list(consts)
        if with_index:
            origin, strides, logical_strides = _index_metadata or (
                -1,
                (0,) * _INDEX_DIMS,
                (0,) * _INDEX_DIMS,
            )
            launch_consts.append(
                (
                    origin,
                    strides,
                    logical_strides,
                )
            )
        plan.fn(
            cin or None,
            cout,
            launch_consts or None,
            cutlass.Int32(len(plan.iteration.shape)),
            _L.stream(device),
        )
        return tuple(outs)
    if plan.tma is not None:
        cin = [_L.read_only(t.as_strided(*v)) for t, v in zip(inputs, plan.tma.inputs)]
        cout = [storage_outs[0].as_strided(*plan.tma.output)]
    elif plan.rowgap is not None:
        rows, row_run, row_step = plan.rowgap
        cin = [
            _L.read_only(_view_rowvec(t, rows, row_run, row_step, plan.V))
            for t in inputs
        ]
        cout = [_view_rowvec(o, rows, row_run, row_run, plan.V) for o in storage_outs]
    else:
        cin = [
            cpu_scalar_arg(t, input_casts[k] if input_casts else cute2torch[compute])
            if t.device.type == "cpu" and t.dim() == 0
            else _L.read_only(
                t.as_strided((1,), (1,)) if t.numel() == 1 else _view_vec(t, plan.V)
            )
            for k, t in enumerate(inputs)
        ]
        cout = [_view_vec(o, plan.V) for o in storage_outs]
    # Scalar values are runtime arguments; changing them does not recompile kernels.
    plan.fn(cin or None, cout, list(consts) or None, _L.stream(device))
    return tuple(outs)
