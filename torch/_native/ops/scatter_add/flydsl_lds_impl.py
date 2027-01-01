"""FlyDSL overrides of ``index_add_``, ``scatter_add_`` and ``embedding_dense_backward``
for many source rows and few destination rows.

``flydsl_lds_kernels`` sums ``dst[idx[i]] += src[i]`` over N whole rows of F elements into
M rows, first in workgroup memory and then in an fp64 workspace, and rounds once. Its
docstring states the accuracy. A call is served when all of the following hold, and goes
to ATen otherwise:

* (M, F, N) is in ``ENABLED_RANGES``, and the address of the source allows the vector
  width used in those measurements.
* The operands are contiguous fp32, bf16 or fp16 rows on one GPU, added along dim 0
  without ``alpha``. The destination of an in-place op overlaps no input.
* The keys are one int32 or int64 index per row. For ``scatter_add_`` that is an int64
  index expanded over the feature dims (stride 0).
* ``N < 2**24``. A count of N ones is then exact in fp32, so means that count through
  these ops stay right.
* The source and the workspace span less than 2**31 bytes, the reach of a 32-bit buffer
  offset.
* Deterministic mode is off, and no operand is a subclass or copy-on-write.
* The GPU is one of ``_SUPPORTED_ARCHES`` and the one FlyDSL compiles for.

``register_to_dispatch()`` registers the overrides. Nothing calls it at import yet.
"""

import functools
import math

import torch

from ... import flydsl_utils as fu
from .flydsl_lds_gate import ENABLED_RANGES


_SUPPORTED_ARCHES = ("gfx950",)
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INT32_MAX = (1 << 31) - 1
_N_MAX = (1 << 24) - 1
_MAX_DIMS = 25  # ATen's TensorInfo limit


@functools.cache
def _kernels():
    # This import loads FlyDSL, which ``import torch`` must not do.
    from . import flydsl_lds_kernels

    return flydsl_lds_kernels


@functools.cache
def _device_ok(index: int) -> bool:
    arch = fu._get_flydsl_device_arch(index)
    if arch not in _SUPPORTED_ARCHES:
        return False
    K = _kernels()
    # Without the trap a key out of range would be ignored instead of failing.
    return K.HAS_DEVICE_TRAP and K.compile_target_arch() == arch


def _plain(*tensors: torch.Tensor) -> bool:
    """No subclass and no copy-on-write tensor. Checked before any shape or pointer is
    read: a FakeTensor's shape can be symbolic, and a wrapper may have no storage. The
    kernels would materialize a copy-on-write tensor."""
    if any(
        torch._C._dispatch_keys(t).has(torch._C.DispatchKey.Python) for t in tensors
    ):
        return False
    return not any(torch._C._is_cow_tensor(t) for t in tensors)


def _in_ranges(op: str, dtype: torch.dtype, m: int, f: int, n: int) -> bool:
    for m_max, n_min, n_max in ENABLED_RANGES.get((op, dtype), {}).get(f, ()):
        if m <= m_max:
            return n_min <= n <= n_max
    return False


def _full_width_loads(src: torch.Tensor, f: int) -> bool:
    """Whether the address of ``src`` allows the vector width that ``f`` does, as in the
    measurements behind the ranges. Narrower loads can lose to ATen."""
    row_bytes = f * src.element_size()
    return src.const_data_ptr() % min(16, row_bytes & -row_bytes) == 0


def _sums_ok(op: str, idx: torch.Tensor, src: torch.Tensor, m: int, f: int) -> bool:
    """Whether to sum the rows of ``src``, ``f`` elements each, into ``m`` rows by the
    keys ``idx`` with the kernels."""
    n = idx.numel()
    if not _in_ranges(op, src.dtype, m, f, n):
        return False
    if not 0 < n <= _N_MAX or m <= 0 or f <= 0 or src.numel() != n * f:
        return False
    if idx.dtype not in (torch.int32, torch.int64):
        return False
    if not src.is_cuda or idx.device != src.device:
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    if not (src.is_contiguous() and idx.is_contiguous()):
        return False
    # The workspace is larger than the output, and N bounds the index.
    if max(src.numel() * src.element_size(), 8 * m * f) > _INT32_MAX:
        return False
    if not _full_width_loads(src, f) or not _device_ok(src.device.index):
        return False
    K = _kernels()
    return K.geometry(m, f, K.vector_width(src, f)) is not None


def _rows_ok(op: str, dst: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> bool:
    """Whether to compute ``dst[idx[i]] += src[i]`` in place with the kernels."""
    return (
        src.dtype == dst.dtype
        and src.device == dst.device
        and src.shape[1:] == dst.shape[1:]
        and _sums_ok(op, idx, src, dst.shape[0], math.prod(dst.shape[1:]))
        and dst.is_contiguous()
        and not torch._C._overlaps(dst, src)
        and not torch._C._overlaps(dst, idx)
    )


def _index_add_cond(self, dim, index, source, *, alpha=1) -> bool:
    return (
        alpha == 1
        and self.dtype in _DTYPES
        and _plain(self, index, source)
        and 0 < self.dim() == source.dim() < _MAX_DIMS
        and dim in (0, -self.dim())
        and index.dim() == 1
        and _rows_ok("index_add_", self, index, source)
    )


def _index_add_impl(self, dim, index, source, *, alpha=1):
    m, n = self.shape[0], index.numel()
    _kernels().row_scatter_add_(self.view(m, -1), index, source.view(n, -1))
    return self


def _row_index(index: torch.Tensor, src: torch.Tensor) -> torch.Tensor | None:
    """The 1-D index behind ``index[:, None].expand_as(src)``, or None if ``index`` was
    not made like that."""
    if index.dtype != torch.int64 or index.shape != src.shape or index.stride(0) != 1:
        return None
    if any(st != 0 for sz, st in zip(index.shape[1:], index.stride()[1:]) if sz != 1):
        return None
    return index.as_strided((index.shape[0],), (1,))


def _scatter_add_cond(self, dim, index, src) -> bool:
    if (
        self.dtype not in _DTYPES
        or not _plain(self, index, src)
        or not 0 < self.dim() == src.dim() < _MAX_DIMS
        or dim not in (0, -self.dim())
    ):
        return False
    idx = _row_index(index, src)
    return idx is not None and _rows_ok("scatter_add_", self, idx, src)


def _scatter_add_impl(self, dim, index, src):
    return _index_add_impl(self, dim, _row_index(index, src), src)


def _embedding_cond(
    grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
) -> bool:
    return (
        not scale_grad_by_freq
        and grad_output.dtype in _DTYPES
        and _plain(grad_output, indices)
        and 0 < grad_output.dim() < _MAX_DIMS
        and indices.dim() < _MAX_DIMS
        and -_INT32_MAX - 1 <= padding_idx <= _INT32_MAX
        and _sums_ok(
            "embedding" if padding_idx < 0 else "embedding_padding",
            indices,
            grad_output,
            num_weights,
            grad_output.shape[-1],
        )
    )


def _embedding_impl(grad_output, indices, num_weights, padding_idx, scale_grad_by_freq):
    rows = grad_output.view(indices.numel(), -1)
    return _kernels().embedding_backward(
        rows, indices.view(-1), num_weights, padding_idx
    )


_OVERRIDES = (
    ("index_add_", _index_add_cond, _index_add_impl),
    ("scatter_add_", _scatter_add_cond, _scatter_add_impl),
    ("embedding_dense_backward", _embedding_cond, _embedding_impl),
)


def register_to_dispatch() -> None:
    for op, cond, impl in _OVERRIDES:
        fu.register_op_override(
            "aten", op, "CUDA", cond=cond, impl=impl, allow_multiple_override=True
        )
