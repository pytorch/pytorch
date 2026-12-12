from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from . import _status as S
from ._ptx import (
    be32,
    be64,
    bswap32,
    ld_relaxed_sys_u64,
    load_i64,
    st_mmio_u64,
    st_relaxed_sys_u32,
    st_u64,
    store_i64,
)


(
    SQ,
    SQ_MASK,
    SQ_NUM,
    QPN,
    SQ_DBREC,
    DB,
    CQ,
    CQ_MASK,
    CQ_LOG,
    CQ_NUM,
    CQ_DBREC,
    RQ_DBREC,
    RCQ,
    RCQ_MASK,
    RCQ_LOG,
    RCQ_DBREC,
    REMOTE,
    RKEY,
    LOCAL,
    LKEY,
) = range(20)
FIELDS: int = 24
PI, SQ_DONE, CQ_PI, CQ_CI, RQ_PI, RCQ_CI = range(6)
STATE: int = 8

OP_RDMA_WRITE: int = 0x08
OP_RDMA_WRITE_IMM: int = 0x09
CQ_UPDATE: int = 0x08
CQE_INVALID: int = 0xF
CQE_REQ_ERR: int = 13
CQE_RESP_ERR: int = 14
MAX_WQE_BYTES: int = 1 << 30


@cute.jit
def field(table: Int64, row: Int64, name: cutlass.Constexpr[int]) -> Int64:
    return load_i64(table, row * Int64(FIELDS) + Int64(name))


@cute.jit
def _write_wqe(
    sq: Int64,
    sq_mask: Int64,
    index: Int64,
    qpn: Int64,
    opcode: cutlass.Constexpr[int],
    flags: Int64,
    remote: Int64,
    rkey: Int64,
    local: Int64,
    lkey: Int64,
    nbytes: Int64,
) -> None:
    wqe = sq + ((index & sq_mask) << Int64(6))
    segments = Int64(3)
    if nbytes == Int64(0):
        segments = Int64(2)
    opmod = be32(((index & Int64(0xFFFF)) << Int64(8)) | Int64(opcode))
    qpn_ds = be32((qpn << Int64(8)) | segments)
    st_u64(wqe, (qpn_ds << Int64(32)) | opmod)
    st_u64(wqe + Int64(8), flags << Int64(24))
    st_u64(wqe + Int64(16), be64(remote))
    st_u64(wqe + Int64(24), be32(rkey))
    st_u64(wqe + Int64(32), (be32(lkey) << Int64(32)) | be32(nbytes))
    st_u64(wqe + Int64(40), be64(local))


@cute.jit
def _ring(sq_dbrec: Int64, db: Int64, qpn: Int64, pi: Int64) -> None:
    cute.arch.fence_acq_rel_sys()
    st_relaxed_sys_u32(sq_dbrec, bswap32(Int32(pi & Int64(0xFFFF))))
    cute.arch.fence_acq_rel_sys()
    st_mmio_u64(
        db,
        (be32(qpn << Int64(8)) << Int64(32)) | be32((pi & Int64(0xFFFF)) << Int64(8)),
    )


@cute.jit
def _poll(
    cq: Int64,
    cq_mask: Int64,
    cq_log: Int64,
    cq_dbrec: Int64,
    ci: Int64,
    deadline: Int64,
    control: Int64,
    bounded: cutlass.Constexpr[bool],
) -> Int64:
    cqe = cq + ((ci & cq_mask) << Int64(6))
    owner = (ci >> cq_log) & Int64(1)
    tail = ld_relaxed_sys_u64(cqe + Int64(56))
    op_own = (tail >> Int64(56)) & Int64(0xFF)
    spins = Int32(0)
    while ((op_own >> Int64(4)) == Int64(CQE_INVALID)) or (
        (op_own & Int64(1)) != owner
    ):
        tail = ld_relaxed_sys_u64(cqe + Int64(56))
        op_own = (tail >> Int64(56)) & Int64(0xFF)
        spins = spins + Int32(1)
        if S.check(
            control,
            spins,
            deadline,
            S.CQ_TIMEOUT,
            cq,
            ci,
            tail,
            bounded,
            S.POLL_CHECK_EVERY,
        ) != Int64(0):
            tail = Int64(S.STOPPED)
            op_own = owner
    if tail != Int64(S.STOPPED):
        opcode = op_own >> Int64(4)
        if opcode == Int64(CQE_REQ_ERR) or opcode == Int64(CQE_RESP_ERR):
            S.fail(
                control, S.CQE_ERROR, cq, opcode, ld_relaxed_sys_u64(cqe + Int64(48))
            )
            tail = Int64(S.STOPPED)
        else:
            st_relaxed_sys_u32(
                cq_dbrec, bswap32(Int32((ci + Int64(1)) & Int64(0xFFFFFF)))
            )
    return tail


@cute.jit
def _completed(tail: Int64, sq_done: Int64) -> Int64:
    high = Int64(((tail >> Int64(32)) & Int64(0xFF)) << Int64(8))
    low = Int64((tail >> Int64(40)) & Int64(0xFF))
    counter = Int64(high | low)
    return Int64(sq_done + (((counter + Int64(1)) - sq_done) & Int64(0xFFFF)))


@cute.jit
def drain(
    table: Int64,
    state: Int64,
    row: Int64,
    need: Int64,
    keep: cutlass.Constexpr[int],
    deadline: Int64,
    control: Int64,
    bounded: cutlass.Constexpr[bool],
) -> Int64:
    s = row * Int64(STATE)
    cq = field(table, row, CQ)
    cq_mask = field(table, row, CQ_MASK)
    cq_log = field(table, row, CQ_LOG)
    cq_num = field(table, row, CQ_NUM)
    cq_dbrec = field(table, row, CQ_DBREC)
    sq_num = field(table, row, SQ_NUM)
    pi = load_i64(state, s + PI)
    sq_done = load_i64(state, s + SQ_DONE)
    cq_pi = load_i64(state, s + CQ_PI)
    cq_ci = load_i64(state, s + CQ_CI)
    live = Int64(1)
    while live != Int64(0) and (
        (pi + need - sq_done > sq_num)
        or (cq_pi + Int64(1) - cq_ci > cq_num)
        or (cq_pi - cq_ci > Int64(keep))
    ):
        tail = _poll(cq, cq_mask, cq_log, cq_dbrec, cq_ci, deadline, control, bounded)
        if tail == Int64(S.STOPPED):
            live = Int64(0)
        else:
            sq_done = _completed(tail, sq_done)
            cq_ci = cq_ci + Int64(1)
    store_i64(state, s + SQ_DONE, sq_done)
    store_i64(state, s + CQ_CI, cq_ci)
    return live


@cute.jit
def post(
    table: Int64,
    state: Int64,
    row: Int64,
    remote_off: Int64,
    local_off: Int64,
    nbytes: Int64,
    imm: cutlass.Constexpr[bool],
    keep: cutlass.Constexpr[int],
    deadline: Int64,
    control: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    count = cutlass.max(
        (nbytes + Int64(MAX_WQE_BYTES - 1)) // Int64(MAX_WQE_BYTES), Int64(1)
    )
    stopped = S.dead(control)
    live = drain(table, state, row, count, keep, deadline, control, bounded)
    if live != Int64(0):
        s = row * Int64(STATE)
        sq = field(table, row, SQ)
        sq_mask = field(table, row, SQ_MASK)
        qpn = field(table, row, QPN)
        remote = field(table, row, REMOTE) + remote_off
        rkey = field(table, row, RKEY)
        local = field(table, row, LOCAL) + local_off
        lkey = field(table, row, LKEY)
        pi = load_i64(state, s + PI)
        for c in cutlass.range(count - Int64(1)):
            off = Int64(c) * Int64(MAX_WQE_BYTES)
            _write_wqe(
                sq,
                sq_mask,
                pi,
                qpn,
                OP_RDMA_WRITE,
                Int64(0),
                remote + off,
                rkey,
                local + off,
                lkey,
                Int64(MAX_WQE_BYTES),
            )
            pi = pi + Int64(1)
        off = (count - Int64(1)) * Int64(MAX_WQE_BYTES)
        last = cutlass.max(nbytes - off, Int64(0))
        if cutlass.const_expr(imm):
            _write_wqe(
                sq,
                sq_mask,
                pi,
                qpn,
                OP_RDMA_WRITE_IMM,
                Int64(CQ_UPDATE),
                remote + off,
                rkey,
                local + off,
                lkey,
                last,
            )
        else:
            _write_wqe(
                sq,
                sq_mask,
                pi,
                qpn,
                OP_RDMA_WRITE,
                Int64(CQ_UPDATE),
                remote + off,
                rkey,
                local + off,
                lkey,
                last,
            )
        pi = pi + Int64(1)
        if stopped == Int64(0):
            _ring(field(table, row, SQ_DBREC), field(table, row, DB), qpn, pi)
            store_i64(state, s + PI, pi)
            store_i64(state, s + CQ_PI, load_i64(state, s + CQ_PI) + Int64(1))


@cute.jit
def receive(
    table: Int64,
    state: Int64,
    row: Int64,
    deadline: Int64,
    control: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    s = row * Int64(STATE)
    ci = load_i64(state, s + RCQ_CI)
    tail = _poll(
        field(table, row, RCQ),
        field(table, row, RCQ_MASK),
        field(table, row, RCQ_LOG),
        field(table, row, RCQ_DBREC),
        ci,
        deadline,
        control,
        bounded,
    )
    cute.arch.fence_acq_rel_sys()
    if tail != Int64(S.STOPPED):
        rq_pi = load_i64(state, s + RQ_PI) + Int64(1)
        st_relaxed_sys_u32(
            field(table, row, RQ_DBREC), bswap32(Int32(rq_pi & Int64(0xFFFF)))
        )
        store_i64(state, s + RCQ_CI, ci + Int64(1))
        store_i64(state, s + RQ_PI, rq_pi)
