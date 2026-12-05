"""
NVSHMEM device functions for Triton on NCCL symmetric memory.

When the NVSHMEM backend is built on NCCL, ``_nvshmem_triton`` exports these in
place of its libnvshmem externs. They keep NVSHMEM's semantics and constants
(e.g. NVSHMEM_SIGNAL_SET = 9, NVSHMEM_CMP_EQ = 0), and resolve a symmetric
address on a peer through the ShmemDeviceState (ShmemDeviceState.hpp) that
``_nvshmemx_cumodule_init`` points the kernel at.

A kernel can only reach a tensor on a peer after the tensor is rendezvoused on
a group of all ranks, and only peers in this rank's NVLink domain for now; it
fails a device assert with a message otherwise.
"""

import functools
import os

import triton
import triton.language as tl
from triton.language import core


# ShmemDeviceState layout.
_RANK = tl.constexpr(0)
_WORLD_SIZE = tl.constexpr(4)
_NUM_ENTRIES = tl.constexpr(8)
_ENTRIES = tl.constexpr(16)
# ShmemDeviceEntry: base, size, peer_bases.
_ENTRY_BYTES = tl.constexpr(24)

_NVSHMEM_TEAM_WORLD = tl.constexpr(0)
_NVSHMEM_SIGNAL_ADD = tl.constexpr(10)
_NVSHMEM_CMP_EQ = tl.constexpr(0)
_NVSHMEM_CMP_NE = tl.constexpr(1)
_NVSHMEM_CMP_GT = tl.constexpr(2)
_NVSHMEM_CMP_LE = tl.constexpr(3)
_NVSHMEM_CMP_LT = tl.constexpr(4)
_NVSHMEM_CMP_GE = tl.constexpr(5)

_COPY_BLOCK = tl.constexpr(1024)


@functools.cache
def _nccl_device_lib() -> str:
    # ncclIrDevComm is a byte copy of the host's ncclDevComm, so the bitcode
    # must come from the same NCCL build as the loaded libnccl.so.
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.split(maxsplit=5)[-1].strip()
            if os.path.basename(path).startswith("libnccl.so"):
                lib = os.path.join(os.path.dirname(path), "libnccl_device.bc")
                if not os.path.exists(lib):
                    raise RuntimeError(
                        f"{lib} not found. NVSHMEM Triton kernels on NCCL need "
                        "NCCL >= 2.32.6, which ships libnccl_device.bc next to "
                        "libnccl.so."
                    )
                return lib
    raise RuntimeError("NVSHMEM Triton kernels on NCCL need libnccl.so to be loaded")


def nccl_extern_libs() -> dict[str, str]:
    """Triton ``extern_libs`` for kernels that call these functions."""
    shim = os.path.join(os.path.dirname(__file__), "_nvshmem_nccl_triton.ll")
    # The shim calls into libnccl_device, so it must be linked first.
    return {"nvshmem_nccl": shim, "libnccl_device": _nccl_device_lib()}


@core.extern
def _state(_semantic=None):  # type: ignore[no-untyped-def]
    return core.extern_elementwise(
        "",
        "",
        [],
        {(): ("torch_nvshmem_state_ptr", core.dtype("int64"))},
        is_pure=True,
        _semantic=_semantic,
    )


@core.extern
def _fence(_semantic=None):  # type: ignore[no-untyped-def]
    return core.extern_elementwise(
        "",
        "",
        [],
        {(): ("torch_nvshmem_fence", core.dtype("int32"))},
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _no_route(addr, pe, _semantic=None):  # type: ignore[no-untyped-def]
    return core.extern_elementwise(
        "",
        "",
        [addr, pe],
        {
            (core.dtype("int64"), core.dtype("int32")): (
                "torch_nvshmem_no_route",
                core.dtype("int32"),
            )
        },
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _barrier(state, _semantic=None):  # type: ignore[no-untyped-def]
    return core.extern_elementwise(
        "",
        "",
        [state],
        {(core.dtype("int64"),): ("torch_nvshmem_barrier_all", core.dtype("int32"))},
        is_pure=False,
        _semantic=_semantic,
    )


@core.extern
def _bad_team(team, _semantic=None):  # type: ignore[no-untyped-def]
    return core.extern_elementwise(
        "",
        "",
        [team],
        {(core.dtype("int64"),): ("torch_nvshmem_bad_team", core.dtype("int32"))},
        is_pure=False,
        _semantic=_semantic,
    )


@triton.jit
def _peer_addr(ptr, pe):  # type: ignore[no-untyped-def]
    """Address of the symmetric address `ptr` on PE `pe`, as an int64."""
    addr = ptr.to(tl.int64)
    state = _state()
    num_entries = tl.load((state + _NUM_ENTRIES).to(tl.pointer_type(tl.int32)))
    entries = tl.load((state + _ENTRIES).to(tl.pointer_type(tl.int64)))
    peer_addr = addr * 0
    i = 0
    while i < num_entries:
        entry = (entries + i * _ENTRY_BYTES).to(tl.pointer_type(tl.int64))
        offset = addr - tl.load(entry)
        if (offset >= 0) & (offset < tl.load(entry + 1)):
            peer_bases = tl.load(entry + 2).to(tl.pointer_type(tl.int64))
            peer_base = tl.load(peer_bases + pe)
            if peer_base != 0:
                peer_addr = peer_base + offset
            i = num_entries
        i += 1
    if peer_addr == 0:
        _no_route(addr, tl.cast(pe, tl.int32))
    return peer_addr


@triton.jit
def _copy(dst, src, nelems):  # type: ignore[no-untyped-def]
    for start in range(0, nelems, _COPY_BLOCK):
        offsets = start + tl.arange(0, _COPY_BLOCK)
        mask = offsets < nelems
        tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


@triton.jit
def _signal_op(sig_addr, signal, sig_op):  # type: ignore[no-untyped-def]
    # Scalar atomics run on one thread, after a CTA barrier.
    ptr = sig_addr.to(tl.pointer_type(tl.int64))
    if sig_op == _NVSHMEM_SIGNAL_ADD:
        tl.atomic_add(ptr, signal, sem="release", scope="sys")
    else:
        tl.atomic_xchg(ptr, signal, sem="release", scope="sys")


@triton.jit
def _satisfied(value, cmp, cmp_val):  # type: ignore[no-untyped-def]
    return (
        ((cmp == _NVSHMEM_CMP_EQ) & (value == cmp_val))
        | ((cmp == _NVSHMEM_CMP_NE) & (value != cmp_val))
        | ((cmp == _NVSHMEM_CMP_GT) & (value > cmp_val))
        | ((cmp == _NVSHMEM_CMP_LE) & (value <= cmp_val))
        | ((cmp == _NVSHMEM_CMP_LT) & (value < cmp_val))
        | ((cmp == _NVSHMEM_CMP_GE) & (value >= cmp_val))
    )


@triton.jit
def _wait_until(ptr, cmp, cmp_val):  # type: ignore[no-untyped-def]
    value = tl.load(ptr, volatile=True)
    while _satisfied(value, cmp, cmp_val) == 0:
        value = tl.load(ptr, volatile=True)
    _fence()
    return value


@triton.jit
def put(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
    """Copies `nelems` elements of `source` to the symmetric `dest` on PE `pe`."""
    tl.static_assert(dest.type == source.type)
    _copy(_peer_addr(dest, pe).to(dest.dtype), source, nelems)
    tl.debug_barrier()


@triton.jit
def get(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
    """Copies `nelems` elements of the symmetric `source` on PE `pe` to `dest`."""
    tl.static_assert(dest.type == source.type)
    _copy(dest, _peer_addr(source, pe).to(source.dtype), nelems)
    tl.debug_barrier()


@triton.jit
def get_nbi(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
    """Like `get`; the copy is complete on return, as after `quiet`."""
    get(dest, source, nelems, pe)


@triton.jit
def putmem_signal_block(dst, src, size_bytes, signal, sig_val, sig_op, pe):  # type: ignore[no-untyped-def]
    """
    Copies `size_bytes` bytes of `src` to the symmetric `dst` on PE `pe`, then
    applies `sig_op` (NVSHMEM_SIGNAL_SET or NVSHMEM_SIGNAL_ADD) with `sig_val`
    to the symmetric uint64 `signal` on PE `pe`, ordered after the data.
    """
    byte_ptr: tl.constexpr = tl.pointer_type(tl.int8)
    _copy(_peer_addr(dst, pe).to(byte_ptr), src.to(byte_ptr), size_bytes)
    _fence()
    _signal_op(_peer_addr(signal, pe), sig_val, sig_op)


@triton.jit
def signal_op(sig_addr, signal, sig_op, pe):  # type: ignore[no-untyped-def]
    """Applies `sig_op` with `signal` to the symmetric uint64 `sig_addr` on PE `pe`."""
    _signal_op(_peer_addr(sig_addr, pe), signal, sig_op)


@triton.jit
def wait_until(ivar, cmp_op, cmp_val):  # type: ignore[no-untyped-def]
    """Waits until the local 32-bit `ivar` compares to `cmp_val` as `cmp_op` (NVSHMEM_CMP_*)."""
    tl.static_assert(
        ivar.type.element_ty.itemsize == 4,
        "wait_until expects a 32-bit type for the synchronization variable",
    )
    _wait_until(ivar, cmp_op, cmp_val)


@triton.jit
def signal_wait_until(signal, cmp, cmp_val):  # type: ignore[no-untyped-def]
    """Waits until the local uint64 `signal` compares to `cmp_val` as `cmp`; returns it."""
    tl.static_assert(
        signal.type.element_ty.itemsize == 8,
        "signal_wait_until expects a 64-bit signal",
    )
    return _wait_until(signal, cmp, cmp_val)


@triton.jit
def fence():  # type: ignore[no-untyped-def]
    """Orders the CTA's prior puts before its later ones."""
    _fence()
    tl.debug_barrier()


@triton.jit
def quiet():  # type: ignore[no-untyped-def]
    """Completes the CTA's prior puts and gets."""
    _fence()
    tl.debug_barrier()


@triton.jit
def my_pe():  # type: ignore[no-untyped-def]
    return tl.load((_state() + _RANK).to(tl.pointer_type(tl.int32)))


@triton.jit
def n_pes():  # type: ignore[no-untyped-def]
    return tl.load((_state() + _WORLD_SIZE).to(tl.pointer_type(tl.int32)))


@triton.jit
def barrier_all():  # type: ignore[no-untyped-def]
    """
    Completes the CTA's prior puts, then synchronizes it with the CTA of the
    same index on every PE.
    """
    _fence()
    _barrier(_state())


@triton.jit
def sync_all():  # type: ignore[no-untyped-def]
    """Synchronizes the CTA with the CTA of the same index on every PE."""
    _barrier(_state())


@triton.jit
def _check_team(team):  # type: ignore[no-untyped-def]
    if team != _NVSHMEM_TEAM_WORLD:
        _bad_team(tl.cast(team, tl.int64))


@triton.jit
def alltoall(team, dest, source, nelems_per_pe):  # type: ignore[no-untyped-def]
    """
    Sends block `pe` of `source` to block `my_pe()` of the symmetric `dest` on
    every PE `pe`, blocks being `nelems_per_pe` elements; `dest` holds every
    PE's block on return. `team` must be NVSHMEM_TEAM_WORLD (0).
    """
    tl.static_assert(dest.type == source.type)
    _check_team(team)
    me = my_pe()
    n = n_pes()
    for i in range(n):
        pe = (me + i) % n
        put(dest + me * nelems_per_pe, source + pe * nelems_per_pe, nelems_per_pe, pe)
    barrier_all()


@triton.jit
def broadcast(team, dest, source, nelems, pe_root):  # type: ignore[no-untyped-def]
    """
    Copies `nelems` elements of `source` on `pe_root` to the symmetric `dest`
    on every PE, `pe_root` included. `team` must be NVSHMEM_TEAM_WORLD (0).
    """
    tl.static_assert(dest.type == source.type)
    _check_team(team)
    if my_pe() == pe_root:
        for pe in range(n_pes()):
            put(dest, source, nelems, pe)
    barrier_all()


@triton.jit
def _combine(a, b, operation: tl.constexpr):  # type: ignore[no-untyped-def]
    if operation == "sum":
        return a + b
    elif operation == "prod":
        return a * b
    elif operation == "min":
        return tl.minimum(a, b)
    else:
        return tl.maximum(a, b)


@triton.jit
def reduce(team, dest, source, nreduce, operation: tl.constexpr):  # type: ignore[no-untyped-def]
    """
    Reduces the first `nreduce` elements of the symmetric `source` across PEs
    with `operation` ("sum", "prod", "min" or "max") into `dest` on every PE.
    `team` must be NVSHMEM_TEAM_WORLD (0).
    """
    tl.static_assert(dest.type == source.type)
    tl.static_assert(
        (operation == "sum")
        | (operation == "prod")
        | (operation == "min")
        | (operation == "max"),
        "reduce supports sum, prod, min and max",
    )
    _check_team(team)
    n = n_pes()
    # Every PE's source is ready before any PE reads it.
    sync_all()
    for start in range(0, nreduce, _COPY_BLOCK):
        offsets = start + tl.arange(0, _COPY_BLOCK)
        mask = offsets < nreduce
        acc = tl.load(_peer_addr(source, 0).to(source.dtype) + offsets, mask=mask)
        for pe in range(1, n):
            peer_source = _peer_addr(source, pe).to(source.dtype)
            acc = _combine(acc, tl.load(peer_source + offsets, mask=mask), operation)
        tl.store(dest + offsets, acc, mask=mask)
    # No PE overwrites its source while another still reads it.
    barrier_all()
