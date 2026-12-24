"""
rocSHMEM Triton integration for AMD GPU (ROCm) builds.

This module provides the rocSHMEM-specific counterpart to the NVSHMEM Triton
integration in _nvshmem_triton.py.  It is only imported on ROCm builds
(i.e. when ``torch.version.hip is not None``).
"""

import functools
import hashlib
import importlib.util
import logging
import os
import tempfile
from typing import Any

import torch
from torch.distributed._symmetric_memory._shmem_triton_utils import (
    run_shmem_init_hook,
    ShmemKernelRegistry,
)
from torch.utils._triton import has_triton


logger = logging.getLogger(__name__)

_ROCM_VERSION = tuple(int(v) for v in (torch.version.rocm or "0.0").split(".")[:2])
# ROCm >= 10.4 rocSHMEM reduce, alltoall and broadcast take no team and use the world team.
_ROCSHMEM_IMPLICIT_TEAM = _ROCM_VERSION >= (10, 4)


class RocshmemLibFinder:
    """
    Find the architecture-specific rocSHMEM device bitcode library.

    Search order:
        1. ``ROCSHMEM_LIB_DIR``, if set (no fallback when the file is missing).
        2. ``$ROCM_HOME/lib`` or ``$ROCM_PATH/lib``, if either is set.
        3. ``lib`` of the ``_rocm_sdk_devel`` package from the ``rocm[devel]``
           wheel, which matches the ROCm version torch depends on.
        4. ``/opt/rocm/lib``, ``/usr/local/lib`` and ``/usr/lib``.

    Steps 2-4 use the precedence of ``torch.utils.cpp_extension._find_rocm_home``,
    but fall through when a directory lacks the bitcode.

    Example::
        export ROCSHMEM_LIB_DIR=/opt/rocm/lib
    """

    found_device_lib_path: str | None = None

    @classmethod
    def find_device_library(cls) -> str:
        if cls.found_device_lib_path is not None:
            return cls.found_device_lib_path

        if not torch.cuda.is_available():
            raise RuntimeError(
                "ROCm/CUDA not available — cannot detect GPU architecture"
            )

        props = torch.cuda.get_device_properties(0)
        # gcnArchName returns e.g. "gfx942:sramecc+:xnack-"
        arch = props.gcnArchName.split(":")[0]
        logger.info("Detected GPU architecture: %s", arch)

        lib_name = f"librocshmem_device_{arch}.bc"

        search_paths = []
        rocm_home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
        if rocm_home:
            search_paths.append(os.path.join(rocm_home, "lib"))
        # find_spec locates the wheel without importing it.
        devel_spec = importlib.util.find_spec("_rocm_sdk_devel")
        if devel_spec is not None and devel_spec.origin is not None:
            search_paths.append(os.path.join(os.path.dirname(devel_spec.origin), "lib"))
        search_paths += [
            "/opt/rocm/lib",
            "/usr/local/lib",
            "/usr/lib",
        ]

        user_lib_dir = os.environ.get("ROCSHMEM_LIB_DIR")
        if user_lib_dir is not None:
            lib_path = os.path.join(user_lib_dir, lib_name)
            if not os.path.exists(lib_path):
                raise RuntimeError(
                    f"rocSHMEM device library not found at ROCSHMEM_LIB_DIR: {lib_path}"
                )
            logger.info("Found rocSHMEM device library: %s", lib_path)
            cls.found_device_lib_path = lib_path
            return lib_path

        lib_path = None
        for path in search_paths:
            candidate = os.path.join(path, lib_name)
            if os.path.exists(candidate):
                lib_path = candidate
                break

        if lib_path is None:
            raise RuntimeError(
                f"rocSHMEM device library '{lib_name}' not found.\n"
                f"Searched: {search_paths}\n"
                "Set ROCSHMEM_LIB_DIR to the directory containing it."
            )
        logger.info("Found rocSHMEM device library: %s", lib_path)
        cls.found_device_lib_path = lib_path
        return lib_path


# Triton can neither read device globals nor pass rocshmem_ctx_t (a {ptr, ptr}
# struct, split into two pointer arguments by the AMDGPU ABI). These wrappers call
# the ctx collectives with ROCSHMEM_CTX_DEFAULT on ROCSHMEM_TEAM_WORLD (team 0),
# like the rocSHMEM reduce wrappers do. Triton links this textual IR before the
# device bitcode and sets its target and datalayout. The wrapper names must contain
# "rocshmem", or Triton will not link the device bitcode (see requires_rocshmem).
# TODO: ROCm >= 10.4 rocSHMEM exports alltoall/broadcast APIs that use the default
# ctx and team, so remove these wrappers once ROCm < 10.4 is no longer supported.
_TEAM_WORLD_WRAPPERS_LL = r"""
@ROCSHMEM_CTX_DEFAULT = external addrspace(1) global { ptr, ptr }
@ROCSHMEM_TEAM_WORLD = external addrspace(4) constant ptr

declare void @rocshmem_ctx_alltoallmem_wg(ptr, ptr, ptr, ptr, ptr, i32) #0
declare void @rocshmem_ctx_broadcastmem_wg(ptr, ptr, ptr, ptr, ptr, i32, i32) #0

define i32 @torch_rocshmem_alltoallmem_wg(i32 %team, i64 %dest, i64 %source, i32 %nbytes) #0 {
  %is_world = icmp eq i32 %team, 0
  br i1 %is_world, label %world, label %unsupported
world:
  %ctx = load { ptr, ptr }, ptr addrspace(1) @ROCSHMEM_CTX_DEFAULT
  %ctx_opaque = extractvalue { ptr, ptr } %ctx, 0
  %team_opaque = extractvalue { ptr, ptr } %ctx, 1
  %team_world = load ptr, ptr addrspace(4) @ROCSHMEM_TEAM_WORLD
  %dest_ptr = inttoptr i64 %dest to ptr
  %source_ptr = inttoptr i64 %source to ptr
  call void @rocshmem_ctx_alltoallmem_wg(ptr %ctx_opaque, ptr %team_opaque, ptr %team_world, ptr %dest_ptr, ptr %source_ptr, i32 %nbytes)
  ret i32 0
unsupported:
  ret i32 -1
}

define i32 @torch_rocshmem_broadcastmem_wg(i32 %team, i64 %dest, i64 %source, i32 %nbytes, i32 %pe_root) #0 {
  %is_world = icmp eq i32 %team, 0
  br i1 %is_world, label %world, label %unsupported
world:
  %ctx = load { ptr, ptr }, ptr addrspace(1) @ROCSHMEM_CTX_DEFAULT
  %ctx_opaque = extractvalue { ptr, ptr } %ctx, 0
  %team_opaque = extractvalue { ptr, ptr } %ctx, 1
  %team_world = load ptr, ptr addrspace(4) @ROCSHMEM_TEAM_WORLD
  %dest_ptr = inttoptr i64 %dest to ptr
  %source_ptr = inttoptr i64 %source to ptr
  call void @rocshmem_ctx_broadcastmem_wg(ptr %ctx_opaque, ptr %team_opaque, ptr %team_world, ptr %dest_ptr, ptr %source_ptr, i32 %nbytes, i32 %pe_root)
  ret i32 0
unsupported:
  ret i32 -1
}

attributes #0 = { convergent mustprogress nounwind }
"""


@functools.cache
def _get_team_world_wrappers_path() -> str:
    # Every @requires_rocshmem kernel hashes this file on each compile, so it must
    # outlive the process that wrote it (e.g. forked children). Use a content-named
    # file in the per-user Triton cache dir, written atomically and never removed.
    import triton

    cache_dir = triton.knobs.cache.dir
    digest = hashlib.sha256(_TEAM_WORLD_WRAPPERS_LL.encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"torch_rocshmem_wrappers_{digest}.ll")
    if not os.path.isfile(path):
        os.makedirs(cache_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=cache_dir, suffix=".ll", delete=False
        ) as f:
            f.write(_TEAM_WORLD_WRAPPERS_LL)
        # NamedTemporaryFile is 0600; other users sharing the cache dir must read it.
        os.chmod(f.name, 0o644)
        os.replace(f.name, path)
    return path


class RocshmemKernelRegistry(ShmemKernelRegistry):
    """Track Triton kernels that need rocSHMEM HIP-module initialization."""

    _to_init: dict[str, Any] = {}


def _rocshmem_init_hook(*args, **kwargs) -> None:  # type: ignore[no-untyped-def]
    """
    Post-compile hook that initializes rocSHMEM device context in the
    compiled HIP module using the existing c10d NVSHMEM entrypoint.
    """
    from torch._C._distributed_c10d import _nvshmemx_cumodule_init

    run_shmem_init_hook(
        kwargs=kwargs,
        registry=RocshmemKernelRegistry,
        module_init=_nvshmemx_cumodule_init,
        logger=logger,
    )


def requires_rocshmem(  # type: ignore[no-untyped-def]
    jit_func,
):
    """
    Decorator to mark a Triton kernel as requiring rocSHMEM device APIs.

    Finds the architecture-specific rocSHMEM bitcode library, registers
    the kernel for post-compile HIP-module initialization, and wraps the
    function so that ``extern_libs`` is injected automatically.

    Example::

        @requires_rocshmem
        @triton.jit
        def my_kernel(...):
            pe = rocshmem_my_pe()
            rocshmem_putmem_wg(dest, src, nbytes, target_pe)

    Set ``ROCSHMEM_LIB_DIR`` to override the default library search path.
    """
    from torch.distributed._symmetric_memory._shmem_triton_utils import (
        build_requires_shmem_decorator,
    )

    return build_requires_shmem_decorator(
        jit_func=jit_func,
        find_device_library=RocshmemLibFinder.find_device_library,
        extern_libs_key="rocshmem",
        registry=RocshmemKernelRegistry,
        init_hook=_rocshmem_init_hook,
        error_prefix="@requires_rocshmem",
        # Before ROCm 10.4, the device library is linked only because the wrapper names contain "rocshmem".
        extra_extern_libs=None
        if _ROCSHMEM_IMPLICIT_TEAM
        else {"torch_rocshmem": _get_team_world_wrappers_path()},
    )


if has_triton():
    import triton
    import triton.language as tl
    from triton.language import core

    # ROCm < 10.1 ships rocSHMEM < 3.7.0, whose device reduce breaks when n_pes * nreduce > 1024.
    _ROCSHMEM_REDUCE_SIZE_LIMITED = tl.constexpr(_ROCM_VERSION < (10, 1))
    _ROCSHMEM_HAS_ALLTOALL_BROADCAST = tl.constexpr(_ROCM_VERSION >= (10, 2))
    _ROCSHMEM_IMPLICIT_TEAM_C = tl.constexpr(_ROCSHMEM_IMPLICIT_TEAM)

    # -----------------------------------------------------------------------
    # rocSHMEM device API — Triton-callable device functions.
    #
    # All symbol names are the direct rocSHMEM device-bitcode names; no
    # NVSHMEM → rocSHMEM translation layer is needed here.
    #
    # RMA (block/wg-scoped):
    #   nvshmemx_putmem_block  → rocshmem_putmem_wg
    #   nvshmemx_getmem_block  → rocshmem_getmem_wg
    #   nvshmemx_getmem_nbi_block → rocshmem_getmem_nbi_wg
    #   nvshmemx_putmem_signal_block → rocshmem_putmem_signal_wg
    # Wait / signal:
    #   nvshmem_int_wait_until    → rocshmem_int_wait_until
    #   nvshmem_signal_wait_until → rocshmem_uint64_wait_until
    # Collectives (wg-scoped):
    #   nvshmem_{T}_{op}_reduce → rocshmem_{T}_{op}_reduce_wg
    # Memory ordering, PE info, barriers: names are identical.
    # -----------------------------------------------------------------------

    @triton.jit
    def put(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
        """Put *nelems* elements from local *source* to *dest* on remote *pe*."""
        tl.static_assert(dest.type == source.type)
        nbytes = nelems * dest.type.element_ty.itemsize
        return _putmem_wg(
            dest.to(tl.int64), source.to(tl.int64), nbytes.to(tl.int64), pe
        )

    @core.extern
    def _putmem_wg(dest, source, size_bytes, pe, _semantic=None):  # type: ignore[no-untyped-def]
        return core.extern_elementwise(
            "",
            "",
            [dest, source, size_bytes, pe],
            {
                (
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int32"),
                ): ("rocshmem_putmem_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def get(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
        """Get *nelems* elements from *source* on remote *pe* into local *dest* (blocking)."""
        tl.static_assert(dest.type == source.type)
        nbytes = nelems * dest.type.element_ty.itemsize
        return _getmem_wg(
            dest.to(tl.int64), source.to(tl.int64), nbytes.to(tl.int64), pe
        )

    @core.extern
    def _getmem_wg(dest, source, size_bytes, pe, _semantic=None):  # type: ignore[no-untyped-def]
        return core.extern_elementwise(
            "",
            "",
            [dest, source, size_bytes, pe],
            {
                (
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int32"),
                ): ("rocshmem_getmem_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def get_nbi(dest, source, nelems, pe):  # type: ignore[no-untyped-def]
        """Non-blocking get; call quiet() for completion."""
        tl.static_assert(dest.type == source.type)
        nbytes = nelems * dest.type.element_ty.itemsize
        return _getmem_nbi_wg(
            dest.to(tl.int64), source.to(tl.int64), nbytes.to(tl.int64), pe
        )

    @core.extern
    def _getmem_nbi_wg(dest, source, size_bytes, pe, _semantic=None):  # type: ignore[no-untyped-def]
        return core.extern_elementwise(
            "",
            "",
            [dest, source, size_bytes, pe],
            {
                (
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int32"),
                ): ("rocshmem_getmem_nbi_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def putmem_signal_block(  # type: ignore[no-untyped-def]
        dst,
        src,
        size_bytes,
        signal,
        sig_val,
        sig_op,
        pe,
    ):
        """Put data to remote PE and atomically update a signal variable."""
        sig_val = 0 << 32 | sig_val
        return _putmem_signal_wg(
            dst.to(tl.int64),
            src.to(tl.int64),
            size_bytes.to(tl.int64),
            signal.to(tl.int64),
            sig_val.to(tl.uint64),
            sig_op,
            pe,
        )

    @core.extern
    def _putmem_signal_wg(  # type: ignore[no-untyped-def]
        dst,
        src,
        size_bytes,
        signal,
        sig_val,
        sig_op,
        pe,
        _semantic=None,
    ):
        return core.extern_elementwise(
            "",
            "",
            [dst, src, size_bytes, signal, sig_val, sig_op, pe],
            {
                (
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("int64"),
                    core.dtype("uint64"),
                    core.dtype("int32"),
                    core.dtype("int32"),
                ): ("rocshmem_putmem_signal_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def wait_until(ivar, cmp_op, cmp_val):  # type: ignore[no-untyped-def]
        """Block until *ivar* satisfies the comparison condition."""
        tl.static_assert(
            ivar.type.element_ty.itemsize == 4,
            "wait_until expects a 32-bit type for the synchronization variable",
        )
        return _int_wait_until(ivar.to(tl.int64), cmp_op, cmp_val)

    @core.extern
    def _int_wait_until(ivar, cmp, cmp_val, _semantic=None):  # type: ignore[no-untyped-def]
        return core.extern_elementwise(
            "",
            "",
            [ivar, cmp, cmp_val],
            {
                (core.dtype("int64"), core.dtype("int32"), core.dtype("int32")): (
                    "rocshmem_int_wait_until",
                    core.dtype("int32"),
                )
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def signal_wait_until(signal, cmp, cmp_val):  # type: ignore[no-untyped-def]
        """Block until a uint64 signal variable satisfies the comparison condition."""
        cmp_val = 0 << 32 | cmp_val
        return _uint64_wait_until(signal.to(tl.int64), cmp, cmp_val.to(tl.uint64))

    @core.extern
    def _uint64_wait_until(signal, cmp, cmp_val, _semantic=None):  # type: ignore[no-untyped-def]
        return core.extern_elementwise(
            "",
            "",
            [signal, cmp, cmp_val],
            {
                (core.dtype("int64"), core.dtype("int32"), core.dtype("uint64")): (
                    "rocshmem_uint64_wait_until",
                    core.dtype("int32"),
                )
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def signal_op(sig_addr, signal, sig_op, pe):  # type: ignore[no-untyped-def]
        """Not available in current rocSHMEM device bitcode."""
        tl.static_assert(
            False,
            "rocshmem has no device-bitcode equivalent for signal_op. "
            "Use rocshmem_uint64_atomic_set or rocshmem_uint64_atomic_add instead.",
        )

    @core.extern
    def fence(_semantic=None):  # type: ignore[no-untyped-def]
        """Ensure ordering of issued remote-memory operations to each target PE."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_fence", core.dtype("int32"))},
            is_pure=False,
            _semantic=_semantic,
        )

    @core.extern
    def quiet(_semantic=None):  # type: ignore[no-untyped-def]
        """Wait for completion of all outstanding remote-memory operations."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_quiet", core.dtype("int32"))},
            is_pure=False,
            _semantic=_semantic,
        )

    @core.extern
    def my_pe(_semantic=None):  # type: ignore[no-untyped-def]
        """Return the PE number of the calling PE."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_my_pe", core.dtype("int32"))},
            is_pure=True,
            _semantic=_semantic,
        )

    @core.extern
    def n_pes(_semantic=None):  # type: ignore[no-untyped-def]
        """Return the total number of PEs."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_n_pes", core.dtype("int32"))},
            is_pure=True,
            _semantic=_semantic,
        )

    @core.extern
    def barrier_all(_semantic=None):  # type: ignore[no-untyped-def]
        """Barrier across all PEs with completion guarantee (workgroup-scoped)."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_barrier_all_wg", core.dtype("int32"))},
            is_pure=False,
            _semantic=_semantic,
        )

    @core.extern
    def sync_all(_semantic=None):  # type: ignore[no-untyped-def]
        """Lightweight synchronization barrier across all PEs (workgroup-scoped)."""
        return core.extern_elementwise(
            "",
            "",
            [],
            {(): ("rocshmem_sync_all_wg", core.dtype("int32"))},
            is_pure=False,
            _semantic=_semantic,
        )

    def _check_world_team(team, op_name, _semantic):  # type: ignore[no-untyped-def]
        if isinstance(team, core.constexpr) and team.value != 0:
            raise ValueError(
                f"Unsupported rocSHMEM {op_name} team: {team.value}. Only team 0 is supported."
            )
        return core.cast(team, core.int32, _semantic=_semantic)

    @core.extern
    def _world_team(team, op_name, _semantic=None):  # type: ignore[no-untyped-def]
        return _check_world_team(team, core._unwrap_if_constexpr(op_name), _semantic)

    @triton.jit
    def alltoall(team, dest, source, nelems_per_pe):  # type: ignore[no-untyped-def]
        """
        All-to-all exchange between all PEs.

        Calls the work-group scoped rocSHMEM alltoallmem on the default context.
        Requires ROCm >= 10.2.

        Args:
            team: The team handle. Only 0 (all PEs) is supported. A compile-time
                team other than 0 raises ValueError. A runtime team other than 0
                does nothing and returns non-zero.
            dest: Destination tensor. Must hold nelems_per_pe * n_pes elements.
            source: Source tensor with nelems_per_pe * n_pes elements. Must be the same type as dest.
            nelems_per_pe: Number of elements to exchange with each PE. The byte
                count is passed as int32 because the rocSHMEM alltoall API takes a
                C ``int``, and rocSHMEM computes n_pes times it as an ``int``.

        Notes:
            - All threads of the work-group must call this function.
            - This is a collective operation that must be called by all PEs.
            - Data layout: source=[data_for_pe0, data_for_pe1, ...], dest=[data_from_pe0, data_from_pe1, ...]

        Example:
            ```
            # Each PE exchanges 10 elements with every other PE
            rocshmem.alltoall(0, dest_tensor, src_tensor, 10)
            ```
        """
        tl.static_assert(
            _ROCSHMEM_HAS_ALLTOALL_BROADCAST,
            "rocshmem alltoall requires ROCm >= 10.2 device bitcode.",
        )
        tl.static_assert(dest.type == source.type)
        nbytes_per_pe = nelems_per_pe * dest.type.element_ty.itemsize
        if _ROCSHMEM_IMPLICIT_TEAM_C:
            if _world_team(team, "alltoall") != 0:
                return -1
        return _alltoallmem_wg(
            team,
            tl.cast(dest, tl.int64),
            tl.cast(source, tl.int64),
            tl.cast(nbytes_per_pe, tl.int32),
        )

    @core.extern
    def _alltoallmem_wg(team, dest, source, nbytes_per_pe, _semantic=None):  # type: ignore[no-untyped-def]
        if _ROCSHMEM_IMPLICIT_TEAM:
            # The caller checks the team; return 0 like the pre-10.4 wrapper.
            core.extern_elementwise(
                "",
                "",
                [dest, source, nbytes_per_pe],
                {
                    (
                        core.dtype("int64"),  # dest ptr
                        core.dtype("int64"),  # source ptr
                        core.dtype("int32"),  # bytes per PE
                    ): ("rocshmem_alltoallmem_wg", core.dtype("int32"))
                },
                is_pure=False,
                _semantic=_semantic,
            )
            return core.to_tensor(0, _semantic=_semantic)
        team = _check_world_team(team, "alltoall", _semantic)
        return core.extern_elementwise(
            "",
            "",
            [team, dest, source, nbytes_per_pe],
            {
                (
                    core.dtype("int32"),  # team (only 0 is supported)
                    core.dtype("int64"),  # dest ptr
                    core.dtype("int64"),  # source ptr
                    core.dtype("int32"),  # bytes per PE
                ): ("torch_rocshmem_alltoallmem_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def broadcast(team, dest, source, nelems, pe_root):  # type: ignore[no-untyped-def]
        """
        Broadcast data from a root PE to all PEs.

        Calls the work-group scoped rocSHMEM broadcastmem on the default context.
        Requires ROCm >= 10.2.

        Args:
            team: The team handle. Only 0 (all PEs) is supported. A compile-time
                team other than 0 raises ValueError. A runtime team other than 0
                does nothing and returns non-zero.
            dest: Destination tensor. All PEs receive data here.
            source: Source tensor on the root PE. Must be the same type as dest.
            nelems: Number of elements to broadcast. The byte count is passed as
                int32 because the rocSHMEM broadcast API takes a C ``int``.
            pe_root: PE number of the root PE that provides the source data.

        Notes:
            - All threads of the work-group must call this function.
            - This is a collective operation that must be called by all PEs.

        Example:
            ```
            # Broadcast 100 elements from PE 0 to all PEs
            rocshmem.broadcast(0, dest_tensor, src_tensor, 100, 0)
            ```
        """
        tl.static_assert(
            _ROCSHMEM_HAS_ALLTOALL_BROADCAST,
            "rocshmem broadcast requires ROCm >= 10.2 device bitcode.",
        )
        tl.static_assert(dest.type == source.type)
        nbytes = nelems * dest.type.element_ty.itemsize
        if _ROCSHMEM_IMPLICIT_TEAM_C:
            if _world_team(team, "broadcast") != 0:
                return -1
        return _broadcastmem_wg(
            team,
            tl.cast(dest, tl.int64),
            tl.cast(source, tl.int64),
            tl.cast(nbytes, tl.int32),
            tl.cast(pe_root, tl.int32),
        )

    @core.extern
    def _broadcastmem_wg(team, dest, source, nbytes, pe_root, _semantic=None):  # type: ignore[no-untyped-def]
        if _ROCSHMEM_IMPLICIT_TEAM:
            # The caller checks the team; return 0 like the pre-10.4 wrapper.
            core.extern_elementwise(
                "",
                "",
                [dest, source, nbytes, pe_root],
                {
                    (
                        core.dtype("int64"),  # dest ptr
                        core.dtype("int64"),  # source ptr
                        core.dtype("int32"),  # size in bytes
                        core.dtype("int32"),  # pe_root
                    ): ("rocshmem_broadcastmem_wg", core.dtype("int32"))
                },
                is_pure=False,
                _semantic=_semantic,
            )
            return core.to_tensor(0, _semantic=_semantic)
        team = _check_world_team(team, "broadcast", _semantic)
        return core.extern_elementwise(
            "",
            "",
            [team, dest, source, nbytes, pe_root],
            {
                (
                    core.dtype("int32"),  # team (only 0 is supported)
                    core.dtype("int64"),  # dest ptr
                    core.dtype("int64"),  # source ptr
                    core.dtype("int32"),  # size in bytes
                    core.dtype("int32"),  # pe_root
                ): ("torch_rocshmem_broadcastmem_wg", core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )

    @triton.jit
    def reduce(team, dest, source, nreduce, operation: tl.constexpr):  # type: ignore[no-untyped-def]
        """
        Performs a collective reduction on tensors across all PEs.

        Calls the work-group scoped rocSHMEM reduce (``rocshmem_{T}_{op}_reduce_wg``).

        Args:
            team: The team handle. Only 0 (all PEs) is supported. A compile-time
                team other than 0 raises ValueError. A runtime team other than 0
                does nothing and returns non-zero.
            dest: Destination tensor for the reduction results.
            source: Source tensor containing data to be reduced. Must be the same type as dest.
            nreduce: The number of elements in the source tensor to reduce. Passed
                as int32 because the rocSHMEM reduce API takes a C ``int``.
            operation: The reduction operation to perform ("sum", "max", "min", "prod").

        Notes:
            - All threads of the work-group must call this function.
            - This is a collective operation that must be called by all PEs.
            - Supported dtypes: int16, int32, int64, float32, float64.
            - On ROCm < 10.1 (rocSHMEM < 3.7.0), returns -1 without reducing if n_pes * nreduce > 1024.

        Example:
            ```
            # Perform a sum reduction on two tensors
            rocshmem.reduce(0, dest_tensor, src_tensor, 100, "sum")
            ```
        """
        tl.static_assert(dest.type == source.type)
        dtype = dest.type.element_ty
        # nreduce is int32 because the rocSHMEM reduce API takes a C `int`.
        if _ROCSHMEM_REDUCE_SIZE_LIMITED:
            if n_pes().to(tl.int64) * nreduce > 1024:
                return -1
        if _ROCSHMEM_IMPLICIT_TEAM_C:
            if _world_team(team, "reduction") != 0:
                return -1
        return _reduce_wg(
            team,
            tl.cast(dest, tl.int64),
            tl.cast(source, tl.int64),
            tl.cast(nreduce, tl.int32),
            operation,
            dtype,
        )

    @core.extern
    def _reduce_wg(team, dest, source, nreduce, operation, dtype, _semantic=None):  # type: ignore[no-untyped-def]
        # Triton dtype -> rocSHMEM type name.
        dtype_to_rocshmem = {
            "int16": "short",
            "int32": "int",
            "int64": "long",
            "fp32": "float",
            "fp64": "double",
        }
        dtype_name = str(dtype).replace("tl.", "")
        if dtype_name not in dtype_to_rocshmem:
            raise TypeError(
                f"Unsupported rocSHMEM reduction dtype: {dtype_name}. "
                f"Supported dtypes: {list(dtype_to_rocshmem.keys())}"
            )
        op_name = operation.value if hasattr(operation, "value") else operation
        supported_ops = {"sum", "max", "min", "prod"}
        if op_name not in supported_ops:
            raise ValueError(
                f"Unsupported reduction operation: '{op_name}'. "
                f"Supported ops are {supported_ops}"
            )
        func = f"rocshmem_{dtype_to_rocshmem[dtype_name]}_{op_name}_reduce_wg"
        if _ROCSHMEM_IMPLICIT_TEAM:
            # The caller checks the team.
            return core.extern_elementwise(
                "",
                "",
                [dest, source, nreduce],
                {
                    (
                        core.dtype("int64"),  # dest ptr
                        core.dtype("int64"),  # source ptr
                        core.dtype("int32"),  # nreduce
                    ): (func, core.dtype("int32"))
                },
                is_pure=False,
                _semantic=_semantic,
            )
        team = _check_world_team(team, "reduction", _semantic)
        return core.extern_elementwise(
            "",
            "",
            [team, dest, source, nreduce],
            {
                (
                    core.dtype("int32"),  # team (only 0 is supported)
                    core.dtype("int64"),  # dest ptr
                    core.dtype("int64"),  # source ptr
                    core.dtype("int32"),  # nreduce
                ): (func, core.dtype("int32"))
            },
            is_pure=False,
            _semantic=_semantic,
        )
