from __future__ import annotations

from typing import Any

import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T


GMEM = cute.AddressSpace.gmem
_V4 = "!llvm.struct<(i32,i32,i32,i32)>"


def _asm(
    ptx: str, constraints: str, *values: Any, result: Any = None, loc: Any, ip: Any
) -> Any:
    return llvm.inline_asm(
        result,
        [v.ir_value(loc=loc, ip=ip) for v in values],
        ptx,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _split(packed: Any, loc: Any, ip: Any) -> tuple[Int32, Int32, Int32, Int32]:
    a, b, c, d = (
        Int32(llvm.extractvalue(T.i32(), packed, [i], loc=loc, ip=ip)) for i in range(4)
    )
    return a, b, c, d


@dsl_user_op
def st_u64(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm("st.global.u64 [$0], $1;", "l,l", Int64(addr), Int64(value), loc=loc, ip=ip)


@dsl_user_op
def st_u32(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm("st.global.u32 [$0], $1;", "l,r", Int64(addr), Int32(value), loc=loc, ip=ip)


@dsl_user_op
def st_relaxed_sys_u32(
    addr: Any, value: Any, *, loc: Any = None, ip: Any = None
) -> None:
    _asm(
        "st.relaxed.sys.global.u32 [$0], $1;",
        "l,r",
        Int64(addr),
        Int32(value),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_mmio_u64(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm(
        "st.mmio.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        Int64(addr),
        Int64(value),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_u32(addr: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        _asm(
            "ld.global.u32 $0, [$1];",
            "=r,l",
            Int64(addr),
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_sys_u64(addr: Any, *, loc: Any = None, ip: Any = None) -> Int64:
    return Int64(
        _asm(
            "ld.relaxed.sys.global.u64 $0, [$1];",
            "=l,l",
            Int64(addr),
            result=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_v4(addr: Any, *, loc: Any = None, ip: Any = None) -> tuple[Any, ...]:
    packed = _asm(
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        Int64(addr),
        result=ir.Type.parse(_V4),
        loc=loc,
        ip=ip,
    )
    return _split(packed, loc, ip)


@dsl_user_op
def st_v4(addr: Any, v: tuple[Any, ...], *, loc: Any = None, ip: Any = None) -> None:
    _asm(
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        Int64(addr),
        *(Int32(x) for x in v),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_sum_v4(
    addr: Any, ptx_type: str, *, loc: Any = None, ip: Any = None
) -> tuple[Any, ...]:
    packed = _asm(
        f"multimem.ld_reduce.relaxed.sys.global.add{ptx_type} {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        Int64(addr),
        result=ir.Type.parse(_V4),
        loc=loc,
        ip=ip,
    )
    return _split(packed, loc, ip)


@dsl_user_op
def multimem_st_v4(
    addr: Any, v: tuple[Any, ...], *, loc: Any = None, ip: Any = None
) -> None:
    _asm(
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        Int64(addr),
        *(Int32(x) for x in v),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bswap32(x: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        _asm(
            "prmt.b32 $0, $1, 0, 0x0123;",
            "=r,r",
            Int32(x),
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def be32(x: Int64) -> Int64:
    return Int64(Int64(bswap32(Int32(x & Int64(0xFFFFFFFF)))) & Int64(0xFFFFFFFF))


@cute.jit
def be64(x: Int64) -> Int64:
    return (be32(x) << Int64(32)) | be32(x >> Int64(32))


@cute.jit
def load_i64(base: Int64, index: Any) -> Int64:
    return cute.arch.load((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, Int64)


@cute.jit
def store_i64(base: Int64, index: Any, value: Int64) -> None:
    cute.arch.store((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, value)
