from typing import Any

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute

from ...cutedsl import launch
from ...cutedsl.aot import export_args
from ...cutedsl.config import (
    COPY_CONVERSION_LAUNCH,
    pointwise_preset_name,
    POINTWISE_TMA_SHAPES,
)
from ...cutedsl.dtypes import cpu_scalar_value, torch2cute
from ...cutedsl.types import Index, MathFn, MathResult, NumericType, Scalar
from . import ops
from .export_metadata import COPY_LAYOUTS
from .kernel import _ElementwiseStrided, _ElementwiseVec, _fake_iteration, _fake_vec
from .layout import TmaLayout
from .table import POINTWISE_DEF_TABLE
from .tma import ElementwiseTma
from .transpose_copy import _CUTE_WORD, _PayloadTranspose, tiled_kernel


class _Arithmetic:
    def __init__(
        self, op: _ElementwiseVec | ElementwiseTma, scalar_type: NumericType
    ) -> None:
        self.op: _ElementwiseVec | ElementwiseTma = op
        self.scalar_type: NumericType = scalar_type

    @cute.jit
    def __call__(
        self,
        x0: cute.Tensor,
        x1: cute.Tensor,
        x2: cute.Tensor,
        y: cute.Tensor,
        c0: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        op = self.op
        op([x0, x1, x2][: op.nin], [y], (self.scalar_type(c0),)[: op.nconsts], stream)


class _HostScalarArithmetic(_Arithmetic):
    def __init__(
        self, op: _ElementwiseVec, scalar_type: NumericType, host_index: int
    ) -> None:
        super().__init__(op, scalar_type)
        self.host_index: int = host_index

    @cute.jit
    def __call__(
        self,
        x0: cute.Tensor,
        x1: cute.Tensor,
        x2: cute.Tensor,
        y: cute.Tensor,
        c0: cutlass.Float32,
        c1: cutlass.Int64,
        host_kind: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        op = self.op
        inputs = [x0, x1, x2][: op.nin]
        inputs[self.host_index] = (c1, host_kind)
        op(
            inputs,
            [y],
            (self.scalar_type(c0),)[: op.nconsts],
            stream,
        )


class _RuntimeStrided(_ElementwiseStrided):
    cpu_rhs: MathFn
    reciprocal_rhs: bool = False

    def __post_init__(self, compute: NumericType) -> None:
        super().__post_init__(compute)
        self.cpu_rhs = self.fn

    @cute.jit
    def _load_input(self, k: int, operand: Any, offset: Index, consts: Any) -> Scalar:
        value = cutlass.Float32(0)
        if consts[k + 1] == 2:
            if cutlass.const_expr(self.output_arguments[k]):
                value = cpu_scalar_value(consts[5], consts[6], cutlass.Float32)
                if consts[4] & 1:
                    value = cutlass.Float32(
                        cpu_scalar_value(consts[5], consts[6], cutlass.BFloat16)
                    )
            else:
                value = cutlass.Float32(
                    cpu_scalar_value(consts[5], consts[6], self.argument_types[k])
                )
        elif consts[k + 1] == 0:
            view = cute.make_tensor(
                cute.recast_ptr(operand.iterator, dtype=cutlass.Float32) + offset,
                cute.make_layout(1),
            )
            value = cutlass.Float32(view[0])
            if cutlass.const_expr(
                self.input_types[k] is cutlass.BFloat16 and not self.output_arguments[k]
            ):
                value = cutlass.Float32(cutlass.BFloat16(value))
        else:
            view = cute.make_tensor(
                cute.recast_ptr(operand.iterator, dtype=cutlass.BFloat16) + offset,
                cute.make_layout(1),
            )
            value = cutlass.Float32(cutlass.BFloat16(view[0]))
        if cutlass.const_expr(self.output_arguments[k]):
            if consts[4] & 1:
                value = cutlass.Float32(cutlass.BFloat16(value))
        return value

    @cute.jit
    def _convert(self, k: int, value: Scalar) -> Scalar:
        if cutlass.const_expr(self.output_arguments[k]):
            return cutlass.Float32(value)
        return self.argument_types[k](value)

    @cute.jit
    def _evaluate(self, vals: tuple[Scalar, ...], consts: Any) -> MathResult:
        if cutlass.const_expr(self.cpu_rhs is not self.fn):
            result = cutlass.Float32(0)
            if consts[2] == 2:
                if cutlass.const_expr(self.reciprocal_rhs):
                    result = cutlass.Float32(vals[0]) * cpu_scalar_value(
                        consts[5], consts[6], cutlass.Float32
                    )
                else:
                    result = self.cpu_rhs(*vals, *consts[: self.nconsts])
            else:
                result = self.fn(*vals, *consts[: self.nconsts])
        else:
            result = self.fn(*vals, *consts[: self.nconsts])
        return result

    @cute.jit
    def _store_output(
        self, operand: cute.Tensor, offset: Index, value: Scalar, consts: Any
    ) -> None:
        value = -value if consts[4] & 2 else value
        if consts[4] & 1 == 0:
            float_target = cute.make_tensor(
                cute.recast_ptr(operand.iterator, dtype=cutlass.Float32) + offset,
                cute.make_layout(1),
            )
            float_target[0] = cutlass.Float32(value)
        else:
            bf_target = cute.make_tensor(
                cute.recast_ptr(operand.iterator, dtype=cutlass.BFloat16) + offset,
                cute.make_layout(1),
            )
            bf_target[0] = value.to(cutlass.BFloat16)


class _GenericArithmetic:
    def __init__(self, op: _ElementwiseStrided, scalar_type: NumericType) -> None:
        self.op: _ElementwiseStrided = op
        self.scalar_type: NumericType = scalar_type

    @cute.jit
    def __call__(
        self,
        x0: cute.Tensor,
        x1: cute.Tensor,
        x2: cute.Tensor,
        y: cute.Tensor,
        c0: cutlass.Float32,
        c1: cutlass.Int64,
        host_kind: cutlass.Int32,
        d0: cutlass.Int32,
        d1: cutlass.Int32,
        d2: cutlass.Int32,
        dy: cutlass.Int32,
        rank: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        op = self.op
        op(
            [x0, x1, x2][: op.nin],
            [y],
            (self.scalar_type(c0), d0, d1, d2, dy, c1, host_kind),
            rank,
            stream,
        )


def build(spec: dict[str, Any]) -> dict[str, Any]:
    import torch

    from .overrides import _signature

    if spec["op"] == "copy_":
        return _build_copy(spec)

    row = next(r for r in POINTWISE_DEF_TABLE if r.aten == spec["op"])
    storage = torch2cute[getattr(torch, spec["dtype"])]
    if len(row.scalars) > 1:
        raise ValueError("AOT arithmetic supports one scalar argument")
    probe = torch.empty((0,), dtype=getattr(torch, spec["dtype"]), device="meta")
    signature = _signature(row, [probe] * row.nin)
    compute = torch2cute[signature.compute]
    casts = (torch2cute[signature.storage],) * row.nin
    results = tuple(torch2cute[d] for d in signature.results)
    scalar_type = torch2cute[signature.arguments[row.nin]] if row.scalars else compute
    if spec["layout"] == "generic":
        generic_op = _RuntimeStrided(
            ops.get_fn(row.fn),
            row.nin,
            1,
            len(row.scalars),
            compute,
            [storage],
            casts,
            result_types=results,
        )
        generic_op.reciprocal_rhs = (
            row.fn.cpu_rhs is not None and row.fn.cpu_rhs.reciprocal_rhs
        )
        generic_op.cpu_rhs = ops.get_fn(row.fn.cpu_rhs or row.fn)
        if any(generic_op.output_arguments):
            generic_op.out_types = (cutlass.Float32,)
            generic_op.result_types = (cutlass.Float32,)
        # FP32/BF16 alignment permits single BF16 stores instead of byte stores.
        return export_args(
            _GenericArithmetic(generic_op, scalar_type),
            *[_fake_iteration(cutlass.Uint8, align=2) for _ in range(4)],
            prefix=f"pointwise_{spec['op'].replace('.', '_')}_{spec['dtype']}_generic",
            read_only=("x0", "x1", "x2"),
        )
    host_index = spec["scalar"] if spec["layout"] == "scalar" and spec["host"] else None
    fn = row.fn.cpu_rhs if host_index == 1 and row.fn.cpu_rhs is not None else row.fn
    cpu_divisor = fn.reciprocal_rhs
    if spec["layout"] in ("dense", "scalar"):
        vector = spec["vec_bits"] // storage.width
        nin = 1 if cpu_divisor else row.nin
        scalar_inputs = tuple(
            spec["layout"] == "scalar" and k == spec["scalar"] and not cpu_divisor
            for k in range(nin)
        )
        host_scalars = tuple(k == host_index and not cpu_divisor for k in range(nin))
        casts = tuple(
            torch2cute[signature.arguments[k]] if host_scalars[k] else casts[k]
            for k in range(nin)
        )
        op = _ElementwiseVec(
            ops.get_fn(fn),
            nin,
            1,
            1 if cpu_divisor else len(row.scalars),
            compute,
            [storage],
            casts,
            vectors_per_thread=spec["work_per_thread"],
            vector=vector,
            scalar_inputs=scalar_inputs,
            host_scalars=host_scalars,
            result_types=results,
        )
        tensors = [_fake_vec(storage, vector) for _ in range(4)]
        tag = f"v{spec['vec_bits']}_e{spec['work_per_thread']}"
        if "bf16_input" in spec:
            index = spec["bf16_input"]
            tensors[index] = _fake_vec(cutlass.BFloat16, vector)
            tensors[2] = tensors[0]
            tag += f"_bf{index}"
        if spec["layout"] == "scalar":
            tag += f"_{'cpu' if spec['host'] else 'cuda'}_scalar{spec['scalar']}"
            if not spec["host"]:
                tensors[spec["scalar"]] = cute.runtime.make_fake_tensor(
                    storage, (1,), stride=(1,), assumed_align=storage.width // 8
                )
        fn = (
            _HostScalarArithmetic(op, scalar_type, host_index)
            if host_index is not None and not cpu_divisor
            else _Arithmetic(op, scalar_type)
        )
    else:
        orientations = tuple(bool(spec["transpose"] & (1 << k)) for k in range(row.nin))
        shape = spec.get("shape", 0)
        rows, cols = (
            POINTWISE_TMA_SHAPES[shape - 1]
            if shape
            else (launch.sym(32), launch.sym(32))
        )
        views = tuple(
            (
                (rows, cols),
                (1, cute.sym_int64(divisibility=16 // (storage.width // 8)))
                if t
                else (cute.sym_int64(divisibility=16 // (storage.width // 8)), 1),
            )
            for t in orientations
        )
        first = sum(orientations) > row.nin - sum(orientations) + 1
        out_strides = (
            (rows * cols, cols, 1) if shape else (cute.sym_int64(), cute.sym_int64(), 1)
        )
        layout = TmaLayout(orientations, views, ((1, rows, cols), out_strides), first)
        op = ElementwiseTma(
            ops.get_fn(row.fn),
            len(row.scalars),
            compute,
            storage,
            storage,
            layout,
            casts,
            results,
            adaptive_groups=pointwise_preset_name(row.fn.preset or row.aten) == "pow"
            and storage is cutlass.BFloat16,
        )
        inputs, outputs = op.fake_args(
            layout,
            (storage,) * row.nin,
            dynamic=op.adaptive_groups,
        )
        tensors = inputs + [inputs[0]] * (3 - row.nin) + outputs
        tag = f"t{spec['transpose']}" + (f"_s{shape}" if shape else "")
        fn = _Arithmetic(op, scalar_type)
    prefix = spec["op"].replace(".", "_")
    return export_args(
        fn,
        *tensors,
        prefix=f"pointwise_{prefix}_{spec['dtype']}_{tag}",
        read_only=("x0", "x1", "x2"),
    )


class _DenseCopy:
    def __init__(
        self,
        src: NumericType,
        dst: NumericType,
        block: int,
        work_per_thread: int,
        vectorized: bool,
    ) -> None:
        self.bitwise: bool = src is dst
        self.vector: int = 128 // max(src.width, dst.width) if vectorized else 1
        self.op, self.tail = [
            _ElementwiseVec(
                ops.get_fn("_copy_bits" if self.bitwise else "_identity"),
                1,
                1,
                int(self.bitwise),
                src if self.bitwise else cutlass.Float32,
                [dst],
                (src,),
                result_types=(dst,),
                block=block,
                vector=vector,
                vectors_per_thread=work_per_thread if vector == self.vector else 1,
            )
            for vector in (self.vector, 1)
        ]
        self.storage: NumericType = src

    @cute.jit
    def __call__(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        count: cutlass.Int32,
        mask: cutlass.Float32,
        stream: cuda.CUstream,
    ) -> None:
        vectors = count // self.vector
        consts = (self.storage(mask),) if cutlass.const_expr(self.bitwise) else ()
        if vectors:
            layout = cute.make_layout((vectors, self.vector), stride=(self.vector, 1))
            self.op(
                [cute.make_tensor(src.iterator, layout)],
                [cute.make_tensor(dst.iterator, layout)],
                consts,
                stream,
            )
        if cutlass.const_expr(self.vector > 1):
            tail = count % self.vector
            if tail:
                layout = cute.make_layout((tail, 1), stride=(1, 1))
                offset = vectors * self.vector
                self.tail(
                    [cute.make_tensor(src.iterator + offset, layout)],
                    [cute.make_tensor(dst.iterator + offset, layout)],
                    consts,
                    stream,
                )


class _RuntimeCopy:
    def __init__(self, word: int, vectorized: bool, large: bool) -> None:
        self.op: _PayloadTranspose = _PayloadTranspose(
            _CUTE_WORD[word], 16 // word if vectorized else 1, False, large
        )

    @cute.jit
    def __call__(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        b: cutlass.Int32,
        middle: cutlass.Int32,
        a: cutlass.Int32,
        inner: cutlass.Int32,
        numel: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        vector = self.op.vector_words
        layout = cute.make_layout((numel // vector, vector), stride=(vector, 1))
        self.op(
            cute.make_tensor(src.iterator, layout),
            cute.make_tensor(dst.iterator, layout),
            (
                b,
                middle,
                a,
                inner // vector,
                numel // inner,
                cutlass.Int32(0),
                cutlass.Int32(0),
            ),
            stream,
        )


def _build_copy(spec: dict[str, Any]) -> dict[str, Any]:
    if spec["layout"] not in COPY_LAYOUTS:
        raise ValueError(f"unknown transpose AOT layout: {spec['layout']}")
    width = spec["word"]
    if spec["layout"] in ("dense", "convert"):
        if spec["layout"] == "convert":
            import torch

            src, dst = (
                torch2cute[getattr(torch, spec[k])] for k in ("src_dtype", "dst_dtype")
            )
            block, work = COPY_CONVERSION_LAUNCH[spec["src_dtype"]]
            full = True
            prefix = f"copy_{spec['src_dtype']}_to_{spec['dst_dtype']}"
        else:
            src = dst = _CUTE_WORD[width]
            block, work, full = 256, spec["work_per_thread"], spec["full"]
            prefix = f"copy_dense_w{width}_e{work}_v{int(full)}"
        return export_args(
            _DenseCopy(src, dst, block, work, full),
            *[
                launch.fake_compact(dtype, (1,), align=16 if full else width)
                for dtype in (src, dst)
            ],
            prefix=prefix,
            read_only=("src",),
        )
    if spec["layout"] == "generic":
        storage = _CUTE_WORD[width] if width else cutlass.Float32
        operator = _ElementwiseStrided if width else _RuntimeStrided
        op = operator(
            ops.get_fn("_copy_bits" if width else "_copy_negative"),
            1,
            1,
            1,
            cutlass.Float32 if not width else storage,
            [storage],
            (storage,),
            result_types=(storage,),
        )
        return export_args(
            _GenericArithmetic(op, storage if width else cutlass.Int32),
            *[
                _fake_iteration(storage if width else cutlass.Uint8, align=width or 2)
                for _ in range(4)
            ],
            prefix=f"copy_generic_w{width}",
            read_only=("x0", "x1", "x2"),
        )
    dtype = _CUTE_WORD[width]
    two_d = spec.get("two_d", False)
    if spec["layout"] == "payload":
        tensors = [
            launch.fake_compact(
                dtype, (launch.sym(),), align=16 if spec["full"] else width
            )
            for _ in range(2)
        ]
        op = _RuntimeCopy(width, spec["full"], spec["large"])
    else:
        op, tensors = tiled_kernel(
            width,
            1,
            False,
            spec["full"],
            spec["layout"] == "vector",
            tma=spec["layout"] == "tma",
            two_d=two_d,
        )
    prefix = f"transpose_{spec['layout']}_w{width}_f{int(spec['full'])}"
    if two_d:
        prefix += "_2d"
    if spec["layout"] == "payload":
        prefix += f"_l{int(spec['large'])}"
    return export_args(op, *tensors, prefix=prefix, read_only=("src",))
