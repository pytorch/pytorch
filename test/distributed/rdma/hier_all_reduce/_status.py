from __future__ import annotations

from typing import Any, NamedTuple, Protocol, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T

import torch

from ._ptx import GMEM


ABORT, CODE, WHERE, A, B = range(5)
WORDS: int = 8
RECORD, DEAD, LOCK = range(3)
CONTROL_WORDS: int = 4
CQ_TIMEOUT: int = 1
CQE_ERROR: int = 2
LL_TIMEOUT: int = 3
FLAG_TIMEOUT: int = 4
STOPPED: int = -1
CHECK_EVERY: int = 16
POLL_CHECK_EVERY: int = 64
AFTER: str = "The communicator cannot do more work. Close it and make a new one."


@dsl_user_op
def block_any(pred: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q; setp.ne.u32 q, $1, 0; bar.red.or.pred p, 0, q; "
            "selp.u32 $0, 1, 0, p; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exit_block(*, loc: Any = None, ip: Any = None) -> None:
    llvm.inline_asm(
        None,
        [],
        "exit;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _word(base: Int64, index: cutlass.Constexpr[int]) -> cute.Pointer:
    return cute.make_ptr(Int64, base, GMEM) + index


@cute.jit
def dead(control: Int64) -> Int64:
    return cute.arch.load(
        _word(control, DEAD).llvm_ptr, Int64, sem="relaxed", scope="gpu"
    )


@cute.jit
def halt(control: Int64) -> None:
    cute.arch.store(_word(control, DEAD).llvm_ptr, Int64(1), sem="relaxed", scope="gpu")


@cute.jit
def _record(control: Int64) -> Int64:
    return cute.arch.load(_word(control, RECORD).llvm_ptr, Int64)


@cute.jit
def stopped(control: Int64) -> cutlass.Boolean:
    abort = cute.arch.load(
        _word(_record(control), ABORT).llvm_ptr, Int64, sem="relaxed", scope="sys"
    )
    return (abort | dead(control)) != Int64(0)


@cute.jit
def _store(record: Int64, index: cutlass.Constexpr[int], value: Int64) -> None:
    cute.arch.store(_word(record, index).llvm_ptr, value, sem="relaxed", scope="sys")


@cute.jit
def fail(
    control: Int64, code: cutlass.Constexpr[int], where: Int64, a: Int64, b: Int64
) -> None:
    halt(control)
    owner = cute.arch.atomic_cas(
        ptr=cute.make_ptr(Int32, control + Int64(8 * LOCK), GMEM).llvm_ptr,
        cmp=Int32(0),
        val=Int32(1),
        sem="relaxed",
        scope="gpu",
    )
    if owner == Int32(0):
        record = _record(control)
        _store(record, A, a)
        _store(record, B, b)
        _store(record, WHERE, where)
        cute.arch.fence_acq_rel_sys()
        _store(record, CODE, Int64(code))
        cute.arch.fence_acq_rel_sys()
        _store(record, ABORT, Int64(1))


@cute.jit
def check(
    control: Int64,
    spins: Int32,
    deadline: Int64,
    code: cutlass.Constexpr[int],
    where: Int64,
    a: Int64,
    b: Int64,
    bounded: cutlass.Constexpr[bool],
    every: cutlass.Constexpr[int] = CHECK_EVERY,
) -> Int64:
    stop = Int64(0)
    if (spins & Int32(every - 1)) == Int32(0):
        if stopped(control):
            halt(control)
            stop = Int64(1)
        if cutlass.const_expr(bounded):
            if stop == Int64(0) and cute.arch.globaltimer() > deadline:
                fail(control, code, where, a, b)
                stop = Int64(1)
    return stop


@cute.jit
def leave_if(stop: Int32) -> None:
    if block_any(stop) != Int32(0):
        exit_block()


@cute.jit
def enter(control: Int64) -> None:
    leave_if(Int32(dead(control) != Int64(0)))


class HierAllReduceError(RuntimeError):
    def __init__(self, message: str, *, code: int = 0, peer: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.peer = peer


class Record(NamedTuple):
    code: int
    where: int
    a: int
    b: int


class Finding(NamedTuple):
    text: str
    peer: int | None


class Part(Protocol):
    def describe(self, record: Record, timeout: str) -> Finding | None: ...


class Status:
    def __init__(self, device: torch.device) -> None:
        self.words = torch.zeros(WORDS, dtype=torch.int64, pin_memory=True)
        self._view: Any = self.words.numpy()
        control = [0] * CONTROL_WORDS
        control[RECORD] = int(self.words.data_ptr())
        self.control = torch.tensor(control, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        self.ptr = int(self.control.data_ptr())

    def abort(self) -> None:
        self._view[ABORT] = 1

    @property
    def stopped(self) -> bool:
        return bool(self._view[ABORT])

    def record(self) -> Record | None:
        v = self._view
        code = int(v[CODE])
        if not code:
            return None
        return Record(code, int(v[WHERE]), int(v[A]), int(v[B]))

    def error(
        self, rank: int, timeout_s: float, parts: Sequence[Part]
    ) -> HierAllReduceError | None:
        if not self.stopped:
            return None
        head = f"hier_all_reduce: rank {rank}"
        record = self.record()
        if record is None:
            return HierAllReduceError(f"{head}: the communicator was aborted. {AFTER}")
        timeout = f"{timeout_s:g} s"
        for part in parts:
            found = part.describe(record, timeout)
            if found is not None:
                return HierAllReduceError(
                    f"{head}: {found.text}. {AFTER}", code=record.code, peer=found.peer
                )
        return HierAllReduceError(
            f"{head}: a kernel stopped with error code {record.code} "
            f"(0x{record.where:x}, {record.a}, {record.b}). {AFTER}",
            code=record.code,
        )
