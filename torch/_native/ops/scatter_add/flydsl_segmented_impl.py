"""FlyDSL deterministic segmented row scatter-add behind ``aten::_index_put_impl_``.

On CUDA/ROCm every nonempty accumulating ``_index_put_impl_`` reaches
``index_put_with_sort``, so an override of that one op sees three public
routes:

* ``index_put_(indices, values, accumulate=True)`` in either mode;
* deterministic dim-0 ``scatter_add`` whose index is 1D or has zero strides
  over the feature dims (ATen squeezes it to one row ID per update);
* deterministic dim-0 ``index_add`` (ATen passes ``source * alpha`` and an
  int64 index; the multiplication and its rounding stay in ATen).

``_cond`` accepts only ``accumulate=True, unsafe=False`` with a contiguous
``self`` ``[M, *tail]``, a contiguous ``values`` ``[N, *tail]`` of the same
fp16/bf16/fp32 dtype, and one leading contiguous 1D int32/int64 index tensor
(trailing ``None``s allowed while ``1 <= len(indices) <= self.ndim``), all on
one device. It declines empty work, broadcast values, any other indexing
pattern, overlap, subclasses (checked before ``_is_cow_tensor``), copy-on-write
tensors, fp64, extents or byte spans beyond the kernels' int32 ABI, and
partial scratch over ``_PARTIALS_BUDGET_BYTES``. It also requires a supported
device, a validated FlyDSL release and a compile target that matches the
device; the device and release checks run before the kernel module, and with
it FlyDSL, is imported.

``_gated_cond`` is the predicate for registration: the checks above, fp32 only
(``_GATED_DTYPES``), a shape inside ``_ENABLED_RANGES`` and the vector width
the benchmarks measured (``_measured_vector_width``). ``register_to_dispatch()``
registers it, but nothing calls it at import yet. Default registration waits
for review of this prototype and for a runtime that lets a FlyDSL compile
precede the first ``import torch._dynamo`` and the first CUDA profiler
session. On the tested ROCm stack either step aborts the process after a
FlyDSL compile, for this kernel and for the default-registered FlyDSL RMSNorm
override alike; the subprocess test
``test_initialization_orders_in_subprocesses`` checks both orders.
``forced_override()`` installs either predicate temporarily for tests and
benchmarks (``cond=_gated_cond`` reproduces the registered behavior); its
default, the ungated ``_cond``, forces every eligible call onto the kernel.
"""

import contextlib
import functools

import torch

from ... import flydsl_utils as fu
from ...common_utils import check_native_version_skip


_SUPPORTED_ARCHES = ("gfx950",)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# The registered gate admits fp32 only. Deterministic scatter_reduce(...,
# "mean") accumulates its numerator and, separately, a count of ones, both in
# the output dtype and both through this op; its backward rebuilds the count
# with scatter_add. The arguments here cannot tell a count from an ordinary
# row sum. In fp16 a count above 65504 rounds to inf, and in bf16 the two calls
# can take different paths (an expanded source falls back while the dense
# ones_like count does not), so the mean or its gradient becomes 0 or NaN
# where ATen stays finite. In fp32 the count is exact (N <= 2**22 < 2**24 in
# _ENABLED_RANGES), so both calls agree whichever path each takes. fp16/bf16
# remain available through forced_override() until a caller that sees the
# whole mean keeps the numerator and the count wide through the division.
_GATED_DTYPES = (torch.float32,)
_INDEX_DTYPES = (torch.int32, torch.int64)
# FlyDSL releases the kernels were validated on (0.3.4 and 0.3.4.x).
_VALIDATED_FLYDSL_RELEASES = ((0, 3, 4),)
_INT32_MAX = (1 << 31) - 1
_PARTIALS_BUDGET_BYTES = 512 << 20

_OP = ("aten", "_index_put_impl_", "CUDA")

# Shape ranges where the FlyDSL kernel beat ATen's index_put_with_sort by at
# least 1.10x for every tested distribution (unique, uniform, shuffled hot rows,
# all-to-one), on MI355X (gfx950), fp16/bf16/fp32, deterministic and default
# modes; shapes between the benchmarked points are interpolated, not measured.
# Outside these ranges ATen is kept; in particular small N (launch/host
# overhead) and widths that cannot use full 16-byte vectors with few updates
# per destination row. Every benchmark used fresh, aligned allocations, so
# _gated_cond also requires the vector width that F alone allows, and it
# applies the ranges to fp32 only.
# Each entry: (min F, max F, full 16-byte vectors required, min N, max N,
# minimum N / M).
#
# F == 1 also beat ATen (at N = 4M with 64 updates per row) but stays on ATen.
# For a run of 64 or more duplicates ATen's indexing_backward_kernel_stride_1
# sums lane-parallel (lane i takes positions i, i + 64, ..., then a shuffle
# tree), while this kernel's short runs and its long-run recomputation sum in
# source order. A run such as [2**127, 2**127, -2**127] therefore overflows
# here but not in ATen. Enable F == 1 again only when both paths use ATen's
# order there.
_ENABLED_RANGES = (
    (64, 1024, True, 200_000, 1 << 22, 1),
    (63, 1024, False, 1 << 20, 1 << 22, 16),
)


def _in_enabled_range(itemsize: int, f: int, n: int, m: int) -> bool:
    full_vectors = f % (16 // itemsize) == 0
    for f_lo, f_hi, need_full, n_lo, n_hi, ratio in _ENABLED_RANGES:
        if f_lo <= f <= f_hi and (full_vectors or not need_full):
            if n_lo <= n <= n_hi and n >= ratio * m:
                return True
    return False


@functools.cache
def _flydsl_release_validated() -> bool:
    if check_native_version_skip():
        return True
    version = fu.runtime_version()
    return (
        version is not None
        and not version.is_prerelease
        and tuple(version.release[:3]) in _VALIDATED_FLYDSL_RELEASES
    )


def _compile_target_matches(device_index: int) -> bool:
    from .flydsl_segmented_kernels import compile_target_arch

    arch = fu._get_flydsl_device_arch(device_index)
    return arch is not None and arch == compile_target_arch()


def _has_python_dispatch(t: torch.Tensor) -> bool:
    return torch._C._dispatch_keys(t).has(torch._C.DispatchKey.Python)


def _span_ok(numel: int, itemsize: int) -> bool:
    return 0 < numel <= _INT32_MAX and numel * itemsize <= _INT32_MAX


def _eligible(self, indices, values, accumulate, unsafe) -> bool:
    if not accumulate or unsafe:
        return False
    if torch.version.hip is None:
        return False
    if not isinstance(indices, (list, tuple)) or not 1 <= len(indices) <= self.dim():
        return False
    rows = indices[0]
    if not isinstance(rows, torch.Tensor) or any(i is not None for i in indices[1:]):
        return False
    tensors = (self, rows, values)
    # _is_cow_tensor raises for Python-dispatch tensors, and the eager router
    # propagates cond exceptions, so subclasses are declined first.
    if any(_has_python_dispatch(t) for t in tensors):
        return False
    if any(
        torch._C._is_cow_tensor(t) for t in tensors
    ):  # pyrefly: ignore[missing-attribute]
        return False
    if self.dtype not in _SUPPORTED_DTYPES or values.dtype != self.dtype:
        return False
    if rows.dtype not in _INDEX_DTYPES or rows.dim() != 1:
        return False
    if not self.is_cuda or rows.device != self.device or values.device != self.device:
        return False
    if self.dim() < 1 or values.dim() != self.dim():
        return False
    n = rows.numel()
    if n == 0 or n > _INT32_MAX:
        return False
    m = self.shape[0]
    # Broadcast values are declined: the shape must be exactly [N, *tail].
    if values.shape[0] != n or values.shape[1:] != self.shape[1:]:
        return False
    if not (self.is_contiguous() and values.is_contiguous() and rows.is_contiguous()):
        return False
    itemsize = self.element_size()
    if m == 0 or not _span_ok(self.numel(), itemsize):
        return False
    if not _span_ok(values.numel(), itemsize) or not _span_ok(n, rows.element_size()):
        return False
    f = values.numel() // n
    if f == 0:
        return False
    # A contiguous self has no internal overlap; values and rows must not alias it.
    if torch._C._overlaps(self, values) or torch._C._overlaps(self, rows):
        return False
    # The device and release checks precede the kernel-module import (which
    # imports FlyDSL), so a rejected device or an unvalidated release neither
    # pays for that import nor raises from it through the eager router.
    device_index = self.device.index
    if device_index is None:
        return False
    if fu._get_flydsl_device_arch(device_index) not in _SUPPORTED_ARCHES:
        return False
    if not _flydsl_release_validated():
        return False
    from .flydsl_segmented_kernels import (
        CHUNK_ROWS,
        Geometry,
        partials_bytes,
        windows_for,
    )

    geo = Geometry.make(f, itemsize)
    if (
        min(n, m) * geo.tiles > _INT32_MAX
        or 2 * windows_for(n, CHUNK_ROWS) * geo.tiles > _INT32_MAX
    ):
        return False
    if partials_bytes(n, f) > _PARTIALS_BUDGET_BYTES:
        return False
    return _compile_target_matches(device_index)


def _measured_vector_width(self, values, f: int) -> bool:
    """Whether the kernel gets the vector width that ``F`` alone allows.

    The benchmarks behind ``_ENABLED_RANGES`` used fresh, aligned allocations.
    A slice that starts off a 16-byte boundary can force narrower accesses
    (down to one element per load), which lost to ATen, so such layouts keep
    ATen until they are measured. Call only after ``_eligible``: it reads
    ``data_ptr()``, which subclasses and copy-on-write tensors must not reach.
    """
    from .flydsl_segmented_kernels import vector_width

    itemsize = self.element_size()
    return vector_width(f, itemsize, self, values) == vector_width(f, itemsize)


def _cond(self, indices, values, accumulate=False, unsafe=False) -> bool:
    """Eligibility only (no benchmark gate); used to force the kernel."""
    return _eligible(self, indices, values, accumulate, unsafe)


def _gated_cond(self, indices, values, accumulate=False, unsafe=False) -> bool:
    """The registration predicate: fp32, eligible, inside a benchmarked range
    and with the benchmarked vector width."""
    if not accumulate or unsafe or not isinstance(indices, (list, tuple)):
        return False
    if not isinstance(self, torch.Tensor) or self.dtype not in _GATED_DTYPES:
        return False
    rows = indices[0] if indices else None
    if not isinstance(rows, torch.Tensor) or not isinstance(values, torch.Tensor):
        return False
    n = rows.numel()
    if n == 0 or self.dim() < 1:
        return False
    m = self.shape[0]
    f = values.numel() // n if values.shape[:1] == (n,) else 0
    if f == 0 or not _in_enabled_range(self.element_size(), f, n, m):
        return False
    if not _eligible(self, indices, values, accumulate, unsafe):
        return False
    return _measured_vector_width(self, values, f)


def _impl(self, indices, values, accumulate=False, unsafe=False):
    from .flydsl_segmented_kernels import segmented_row_scatter_add_

    n = indices[0].numel()
    segmented_row_scatter_add_(
        self.view(self.shape[0], -1), indices[0], values.view(n, -1)
    )
    return self


def register_to_dispatch() -> None:
    """Register the gated override (``_gated_cond``) of ``_index_put_impl_``.

    Not called at import: default registration is held (see the module
    docstring), at least until ``test_initialization_orders_in_subprocesses``
    passes rather than skips on the target stack. Calling this from
    ``scatter_add/__init__.py``, which runs during ``import torch`` before the
    registry installs its graphs, restores it. A later call only appends to
    the registry's graphs and installs nothing; use ``forced_override``.
    """
    fu.register_op_override(
        *_OP, cond=_gated_cond, impl=_impl, allow_multiple_override=True
    )


@contextlib.contextmanager
def _restored_registry():
    """Save this op's override graph and the registry's lookup maps; on exit,
    restore them and reinstall the op's previous router (or remove it)."""
    from torch._native import registry

    before = list(registry._graphs.get(_OP, []))
    maps = (
        registry._dsl_name_to_lib_graph,
        registry._op_symbol_to_lib_graph,
        registry._dispatch_key_to_lib_graph,
    )
    map_before = [{k: list(v) for k, v in mp.items()} for mp in maps]
    try:
        yield registry
    finally:
        for mp, saved in zip(maps, map_before):
            mp.clear()
            mp.update(saved)
        if before:
            registry._graphs[_OP] = before
            registry._register_overrides_from_graph(
                *_OP, before, filter_state=registry._filter_state
            )
        else:
            registry._graphs.pop(_OP, None)
            registry._destroy_override(*_OP)
            overload = registry._resolve_overload(_OP[0], _OP[1])
            registry._native_decomp_overrides.pop((overload, _OP[2]), None)


@contextlib.contextmanager
def forced_override(cond=_cond, impl=_impl):
    """Route ``_index_put_impl_`` through ``cond``/``impl`` alone, then restore.

    For tests and benchmarks: the default ``cond`` is eligibility without the
    benchmark gate, so every eligible call is forced onto the kernel;
    ``cond=_gated_cond`` behaves as the registered override would.
    ``register_op_override`` only appends to the registry's graphs, which are
    installed once at ``import torch``. This temporarily replaces the op's
    graph with the one new node (so another registered node cannot serve the
    call first), installs it explicitly and, on exit, restores the graph, the
    registration maps and the installed router. Yields False when the FlyDSL
    runtime gate rejects the registration.
    """
    with _restored_registry() as registry:
        before = len(registry._graphs.get(_OP, []))
        fu.register_op_override(
            *_OP, cond=cond, impl=impl, allow_multiple_override=True
        )
        graph = registry._graphs.get(_OP, [])
        if len(graph) == before:
            yield False
            return
        registry._graphs[_OP] = [graph[-1]]
        registry._register_overrides_from_graph(
            *_OP, registry._graphs[_OP], filter_state=registry._filter_state
        )
        yield True
