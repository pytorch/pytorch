"""CUDA aten reduction overrides backed by the CuteDSL kernels.

Conditions check capability and fall through to ATen for unsupported calls.
Supported layouts use a fast path or the general TensorIterator decode. Misaligned, 0-d
and empty inputs, and dtype= requests that narrow the input, run the catch-all
kernel_general.reduce_any. Both replay earlier calls' launches. Full prod and the
Python out= overloads (sum.IntList_out, mean.out, mean.dtype_out, amax.out, amin.out,
prod.int_out) are not registered here. Full prod stays on ATen, as do the out=
overloads unless native AOT covers the call (below), and ATen's results can differ
bitwise from the served overloads', unless PYTORCH_SUM_INNER_TREE has cutedsl_impl
register sum.IntList_out and prod.int_out. aten::sum.out (the dtype-only at::sum_out)
routes through sum.default to sum.dim_IntList and is served.

Of the launch policies, these one-field operations reach only the one-field rules;
index and Welford rules serve direct kernel calls.

Opt out with torch.backends.python_native.cutedsl.enabled = False, which turns off
every conditional CuTeDSL override, not only these (unconditional ones such as
quantize_tensor's stay), or per overload with
disable_operations("sum.dim_IntList", "mean.dim", "prod.dim_int", "amax", "amin"). Names
need the full overload: disable_operations("sum") matches nothing. Disabling
sum.dim_IntList or prod.dim_int also drops PYTORCH_SUM_INNER_TREE's registration of that
symbol. cutedsl.disabled() does the same as enabled = False while its block runs
(process-wide), along with native AOT for every DSL except unconditional kernels.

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


def _make_impl(trait_type: Callable[[], Any], key: str) -> Callable[..., torch.Tensor]:
    def make_trait() -> Any:
        # Lazy: importing cutlass at module import would pull the DSL into `import torch`.
        import cutlass

        return trait_type()(acc=cutlass.Float32)

    def impl(
        self: torch.Tensor,
        dim: _Dim = None,
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_dtype = self.dtype if dtype is None else dtype
        red = _normalize_dims(dim, self.dim())
        dims = None if red is None else sorted(red)
        cast = _load_dtype(self, dtype)
        # The fast paths are measured and tested from 16-byte aligned bases only.
        aligned = const_data_ptr(self) % 16 == 0
        fast = cast is None and aligned and self.dim() > 0 and self.numel() > 0
        args = (make_trait, key, self, dims, out_dtype)
        out = kg.replay_reduce(*args, catch_all=not fast, load_dtype=cast)
        return _keepdim_reshape(out, self.shape, red, keepdim)

    return impl


_sum_impl = _make_impl(lambda: T.SumOps, "sum")
_mean_impl = _make_impl(lambda: T.MeanOps, "mean")
_prod_impl = _make_impl(lambda: T.ProdOps, "prod")
_amax_impl = _make_impl(lambda: T.AMaxOps, "amax")
_amin_impl = _make_impl(lambda: T.AMinOps, "amin")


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
    )
    for op, cond, impl in overrides:
        impl = cuda_device_guard(impl)
        cu.register_op_override(
            "aten", op, "CUDA", cond=cond, impl=impl, try_initialize_runtime=_runtime_ok
        )
