"""CUDA aten reduction overrides backed by the CuteDSL kernels.

Conditions check capability and fall through to ATen for unsupported calls.
Supported layouts use a fast path or the general TensorIterator decode. Misaligned, 0-d
and empty inputs, and dtype= requests that narrow the input, run the catch-all
kernel_general.reduce_any. Both replay earlier calls' launches. The out= overloads
(sum.IntList_out, mean.out, which mean.dtype_out redispatches to, amax.out, amin.out and
prod.int_out) compute in out's dtype and resize out as ATen does. The kernels write a
contiguous out directly, a strided one receives a copy unless the catch-all serves the
call, and one sharing the input's storage receives a copy of a fresh result. ATen keeps
outs with stride-0 dims, which TensorIterator reduces over, outs outside fp16, bf16 and
fp32, subclass outs and outs on another device, and raises for a dtype= other than
out's and for amax and amin outs whose dtype differs from the input's.
Under PYTORCH_SUM_INNER_TREE, cutedsl_impl's sum.IntList_out and prod.int_out come
first. Full prod is not registered and stays on ATen. aten::sum.out (the dtype-only
at::sum_out) routes through sum.default to sum.dim_IntList and is served.

Of the launch policies, these one-field operations reach only the one-field rules;
index and Welford rules serve direct kernel calls.

Opt out with torch.backends.python_native.cutedsl.enabled = False, which turns off
every conditional CuTeDSL override, not only these (unconditional ones such as
quantize_tensor's stay), or per overload with
disable_operations("sum.dim_IntList", "mean.dim", "prod.dim_int", "amax", "amin") and
the out= overload names above. Names need the full overload: disable_operations("sum")
matches nothing. Disabling sum.dim_IntList, prod.dim_int or their out= overloads also
drops PYTORCH_SUM_INNER_TREE's registration of that symbol. cutedsl.disabled() does the
same as enabled = False while its block runs (process-wide), along with native AOT for
every DSL except unconditional kernels.

Builds with the native-AOT reduction kernels (aot.py) also serve covered calls from them,
including out= calls of the overloads above (mean.dtype_out as a full reduction), except
while PYTORCH_NATIVE_INNER_TREE is set, or PYTORCH_SUM_INNER_TREE for sum and prod,
since the kernels have no inner-tree order. Only torch._native.set_aot_enabled(False),
TORCH_DISABLE_NATIVE_AOT=1 and cutedsl.disabled() turn those kernels off;
cutedsl.enabled = False, disable_operations and TORCH_DISABLE_NATIVE_JIT=1 do not.

PYTORCH_NATIVE_INNER_TREE also orders served calls: a user who asks for the inner-tree
order gets it, and serving an unordered request in that order is fine. The condition
ignores the order, so with the variable set to "strict" a served call whose layout
cannot take the inner tree raises; with "1" it warns and runs unordered. "" and "0"
leave the order off, and any other value makes served calls raise ValueError. Calls
the condition declines go to ATen, which does not follow the order.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING, TypeAlias

import torch

from ... import cutedsl_utils as cu
from ...utils import capability as cap
from ...utils.device import cuda_device_guard
from ...utils.lazy import LazyModule
from ...utils.tensor import const_data_ptr


if TYPE_CHECKING:
    from . import kernel_general as kg, traits as T
else:
    # T and kg import `cutlass`, which `import torch` must not do (see
    # test_no_dsl_imports_after_import_torch). Only the *_impl functions touch them.
    T = LazyModule("torch._native.ops.reductions.traits")
    kg = LazyModule("torch._native.ops.reductions.kernel_general")


log = logging.getLogger(__name__)

_Dim: TypeAlias = int | Sequence[int] | None
_Red: TypeAlias = set[int] | None


# Compute-capability majors served by default: Hopper and Blackwell.
_ARCH_MAJORS = (9, 10)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _normalize_dims(dim: _Dim, ndim: int) -> _Red:
    """Normalize aten dimensions, returning None for reduce-all."""
    if dim is None or ndim == 0:
        return None
    dims = [dim] if isinstance(dim, int) else list(dim)
    if not dims:
        return None
    return {d % ndim for d in dims}


def _dims_ok(dim: _Dim, ndim: int) -> bool:
    if ndim > 64:
        return False
    if dim is None:
        return True
    # ATen wraps a 0-d tensor's dims as if it had one.
    n = max(ndim, 1)
    dims = [dim] if isinstance(dim, int) else list(dim)
    if len(dims) == 1:
        return -n <= dims[0] < n
    if not dims:
        return True
    if not all(-n <= d < n for d in dims):
        return False
    norm = [d % n for d in dims]
    return len(set(norm)) == len(norm)


def _keepdim_reshape(
    out: torch.Tensor,
    x_shape: Sequence[int],
    red: _Red,
    keepdim: bool,
) -> torch.Tensor:
    if not keepdim:
        return out
    target = (
        [1] * len(x_shape)
        if red is None
        else [1 if i in red else s for i, s in enumerate(x_shape)]
    )
    return kg._as_shape(out, target)


def _load_dtype(self: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype | None:
    """The dtype ATen casts the input to before it reduces, if that rounds it; the
    kernels accumulate in fp32, so same-dtype and fp32 requests need no cast."""
    return None if dtype in (None, self.dtype, torch.float32) else dtype


def _reduces_empty(self: torch.Tensor, dim: _Dim) -> bool:
    red = _normalize_dims(dim, self.dim())
    return self.numel() == 0 if red is None else any(self.shape[d] == 0 for d in red)


def _base_cond(self: torch.Tensor, dim: _Dim) -> bool:
    # A condition must decline unsupported calls without raising. Cheap metadata checks
    # come first, so unserved GPUs decline right after the dtype and is_traced, which
    # keeps fake CUDA tensors from querying (and initializing) CUDA. _cond's shape checks
    # also follow is_traced: on a symbolic-shape fake tensor they would add guards. The
    # Negative fallback resolves negative-bit views before the CUDA key, so is_neg() is a
    # guard for reduce_any, which reads storage as is.
    return (
        self.dtype in _SUPPORTED_DTYPES
        and not cap.is_traced(self)
        and cap.device_ok(self, _ARCH_MAJORS)
        and _dims_ok(dim, self.dim())
        and not self.is_neg()
    )


def _cond(self: torch.Tensor, dim: _Dim = None, keepdim: bool = False) -> bool:
    # amax and amin have no identity, so ATen raises for an empty reduction; keep its error.
    return _base_cond(self, dim) and not _reduces_empty(self, dim)


def _dtype_cond(
    self: torch.Tensor,
    dim: _Dim = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> bool:
    return _base_cond(self, dim) and (dtype is None or dtype in _SUPPORTED_DTYPES)


def _resize_out(out: torch.Tensor, shape: list[int]) -> None:
    """at::native::resize_output, which aten::_resize_output_ implements only for Meta."""
    if list(out.shape) == shape:
        return
    if out.numel() != 0:
        # Attribute the warning to the caller's frame, as ATen's TORCH_WARN is.
        frame, level, here = sys._getframe(), 1, os.path.dirname(torch.__file__)
        while frame.f_back is not None and frame.f_code.co_filename.startswith(here):
            frame, level = frame.f_back, level + 1
        warnings.warn(
            f"An output with one or more elements was resized since it had shape "
            f"{list(out.shape)}, which does not match the required output shape {shape}. "
            "This behavior is deprecated, and in a future PyTorch release outputs will not "
            "be resized unless they have zero elements. You can explicitly reuse an out "
            "tensor t by resizing it, inplace, to zero elements with t.resize_(0).",
            stacklevel=level,
        )
    out.resize_(shape)


def _out_cond(
    self: torch.Tensor,
    dim: _Dim = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor,
) -> bool:
    # ATen computes in out's dtype unless dtype= is given, and raises unless they match.
    # Internally overlapping outs, which TensorIterator reduces over, stay on ATen.
    return (
        _dtype_cond(self, dim, keepdim, dtype=out.dtype)
        and dtype in (None, out.dtype)
        and type(out) is torch.Tensor
        and out.device == self.device
        and torch._debug_has_internal_overlap(out) != 1
    )


def _minmax_out_cond(
    self: torch.Tensor, dim: _Dim = None, keepdim: bool = False, *, out: torch.Tensor
) -> bool:
    # ATen requires out to keep the input dtype; _cond's empty check follows is_traced.
    same = out.dtype == self.dtype
    return same and _out_cond(self, dim, out=out) and not _reduces_empty(self, dim)


def _make_impls(
    trait_type: Callable[[], Any], key: str
) -> tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]:
    """The functional and out= implementations of one reduction."""

    def make_trait() -> Any:
        # Lazy: importing cutlass at module import would pull the DSL into `import torch`.
        import cutlass

        return trait_type()(acc=cutlass.Float32)

    def reduce(
        self: torch.Tensor,
        red: _Red,
        out_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dims = None if red is None else sorted(red)
        cast = _load_dtype(self, out_dtype)
        # The fast paths are measured and tested from 16-byte aligned bases only.
        aligned = const_data_ptr(self) % 16 == 0
        fast = cast is None and aligned and self.dim() > 0 and self.numel() > 0
        args = (make_trait, key, self, dims, out_dtype)
        return kg.replay_reduce(*args, catch_all=not fast, load_dtype=cast, out=out)

    def impl(
        self: torch.Tensor,
        dim: _Dim = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        red = _normalize_dims(dim, self.dim())
        res = reduce(self, red, self.dtype if dtype is None else dtype)
        return _keepdim_reshape(res, self.shape, red, keepdim)

    def out_impl(
        self: torch.Tensor,
        dim: _Dim = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        red = _normalize_dims(dim, self.dim())
        reduced = sorted(range(self.dim()) if red is None else red)
        shape = [1 if i in reduced else s for i, s in enumerate(self.shape)]
        if not keepdim:
            shape = [s for i, s in enumerate(self.shape) if i not in reduced]
        _resize_out(out, shape)
        reduce(self, red, out.dtype, out.squeeze(tuple(reduced)) if keepdim else out)
        return out

    return impl, out_impl


_sum_impl, _sum_out_impl = _make_impls(lambda: T.SumOps, "sum")
_mean_impl, _mean_out_impl = _make_impls(lambda: T.MeanOps, "mean")
_prod_impl, _prod_out_impl = _make_impls(lambda: T.ProdOps, "prod")
_amax_impl, _amax_out_impl = _make_impls(lambda: T.AMaxOps, "amax")
_amin_impl, _amin_out_impl = _make_impls(lambda: T.AMinOps, "amin")


@functools.cache
def _runtime_ok() -> bool:
    """Whether CuTeDSL and the reduction kernel modules import. Registration checks only
    the package, so without this a CuTeDSL that fails to import would make served eager
    calls raise; compile and launch failures still do."""
    try:
        for name in ("kernel_general", "kernel_coltile", "kernel_xcta"):
            importlib.import_module(f"torch._native.ops.reductions.{name}")
    except Exception:
        log.info("CuTeDSL failed to import; reduction overrides decline", exc_info=True)
        return False
    return True


def register_reduction_overrides() -> None:
    # cu.register_op_override is a no-op when the CuteDSL runtime is unavailable.
    overrides = (
        ("sum.dim_IntList", _dtype_cond, _sum_impl),
        ("mean.dim", _dtype_cond, _mean_impl),
        ("amax", _cond, _amax_impl),
        ("amin", _cond, _amin_impl),
        ("prod.dim_int", _dtype_cond, _prod_impl),
        ("sum.IntList_out", _out_cond, _sum_out_impl),
        ("mean.out", _out_cond, _mean_out_impl),
        ("amax.out", _minmax_out_cond, _amax_out_impl),
        ("amin.out", _minmax_out_cond, _amin_out_impl),
        ("prod.int_out", _out_cond, _prod_out_impl),
    )
    for op, cond, impl in overrides:
        impl = cuda_device_guard(impl)
        cu.register_op_override(
            "aten", op, "CUDA", cond=cond, impl=impl, try_initialize_runtime=_runtime_ok
        )
