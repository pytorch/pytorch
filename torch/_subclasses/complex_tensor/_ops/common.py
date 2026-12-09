from collections.abc import Callable
from typing import Any, Never, overload, TypeAlias
from typing_extensions import ParamSpec, TypeIs, TypeVar

import torch
from torch import Tensor
from torch._decomp import decomposition_table
from torch._ops import OpOverload, OpOverloadPacket
from torch._prims_common import elementwise_dtypes, ELEMENTWISE_TYPE_PROMOTION_KIND
from torch._refs import is_complex as _is_complex
from torch.types import Number
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_map_only, tree_unflatten

from .._core import ComplexTensor, InterleavedComplexTensor


aten = torch.ops.aten

_P = ParamSpec("_P")
_R = TypeVar("_R")

OpType: TypeAlias = OpOverloadPacket | OpOverload

# pyrefly: ignore [implicit-any]
TableType: TypeAlias = dict[OpType, Callable]

# Mapping from ops to implementations
COMPLEX_OPS_TABLE: TableType = {}

# Ops that expand complex multiply into four real ops (different accumulation order
# than native complex BLAS).
BINARY_NONLINEAR_OPS: set[OpType] = set()

COMPLEX_TO_REAL = {
    torch.complex128: torch.float64,
    torch.complex64: torch.float32,
    torch.complex32: torch.float16,
}

REAL_TO_COMPLEX = {v: k for k, v in COMPLEX_TO_REAL.items()}

# Used to promote dtypes in `promote_real_cpu_tensors`
PROMOTE_TYPES = {
    torch.float16: torch.float32,
    torch.bfloat16: torch.float32,
    torch.complex32: torch.complex64,
}


def is_complex_tensor(obj: Any, /) -> TypeIs[ComplexTensor]:
    r"""Returns True if the input is a ComplexTensor, else False

    Args:
        a: any input

    Examples:

        >>> # xdoctest: +SKIP
        >>> from torch.complex import ComplexTensor
        >>> data = torch.zeros((3, 2), dtype=torch.complex64)
        >>> ct = ComplexTensor.from_interleaved(data)
        >>> is_complex_tensor(ct)
        True
    """
    return isinstance(obj, ComplexTensor | InterleavedComplexTensor)


@overload
def promote_tensors(
    *tensors: ComplexTensor,
) -> tuple[torch.dtype, tuple[ComplexTensor, ...]]: ...


@overload
def promote_tensors(
    *tensors: Tensor,
) -> tuple[torch.dtype, tuple[Tensor, ...]]: ...


def promote_tensors(
    *tensors: Tensor | ComplexTensor,
) -> tuple[torch.dtype, tuple[Tensor | ComplexTensor, ...]]:
    """
    Promotes all tensors to a common dtype.
    Additionally promotes CPU tensors to at least `float32`.
    """
    # Like native, zero-dim tensors and scalars only promote to a higher category.
    _, out_dt = elementwise_dtypes(
        *tensors, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    prom_dt = PROMOTE_TYPES.get(out_dt, out_dt)

    def promote(t: Tensor | ComplexTensor | Number) -> Tensor | ComplexTensor:
        if not prom_dt.is_complex or (isinstance(t, Tensor) and t.dtype.is_complex):
            if isinstance(t, Tensor):
                return t.to(prom_dt)
            return torch.asarray(t, dtype=prom_dt)
        # Avoid complex copies of real operands, which would need complex kernels.
        real_dt = complex_to_real_dtype(prom_dt)
        re, im = split_complex_arg(t)
        re, im = (
            x.to(real_dt) if isinstance(x, Tensor) else torch.asarray(x, dtype=real_dt)
            for x in (re, im)
        )
        return ComplexTensor(re, im)

    return out_dt, tuple(promote(t) for t in tensors)


def register_complex(
    op: OpType,
    func_impl: Callable[..., Any] | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    """Decorator to register an implementation for some ops in some dispatch tables"""

    def inner(func: Callable[_P, _R]) -> Callable[_P, _R]:
        if COMPLEX_OPS_TABLE.get(op, func) is not func:
            raise RuntimeError(f"Attempted to register multiple functions for {op}")
        COMPLEX_OPS_TABLE[op] = func
        return func

    if func_impl is None:
        return inner

    return inner(func_impl)


FORCE_TEST_LIST: list[OpType] = []


def register_force_test(
    op: OpType, func_impl: Callable[..., Any] | None = None
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    """Will attempt to test these ops even if they err on "normal" inputs"""
    FORCE_TEST_LIST.append(op)
    return register_complex(op, func_impl)


REAL_TO_COMPLEX_OPS: set[OpOverload] = set()


def register_real_to_complex(
    op: OpOverload, func_impl: Callable[..., Any] | None = None
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    """Register a real-input op that constructs a ComplexTensor under WrapComplexMode."""
    REAL_TO_COMPLEX_OPS.add(op)
    return register_complex(op, func_impl)


# Only decompositions verified by `test_decompositions` in `test/complex_tensor`.
DECOMPOSED_OPS: set[OpType] = {
    aten.addcdiv,
    aten.addcmul,
    aten.alias_copy,
    aten.arange,
    aten.block_diag,
    aten.count_nonzero,
    aten.diagonal_copy,
    aten.empty_strided,
    aten.expand_copy,
    aten.eye,
    aten.full,
    aten.index_copy,
    aten.index_fill,
    aten.item,
    aten.ldexp,
    aten.lerp,
    aten.logaddexp,
    aten.logsumexp,
    aten.meshgrid,
    aten.mv,
    aten.norm,
    aten.ones,
    aten.permute_copy,
    aten.randn,
    aten.renorm,
    aten.roll,
    aten.rot90,
    aten.sinc,
    aten.split_with_sizes_copy,
    aten.squeeze_copy,
    aten.std,
    aten.t_copy,
    aten.transpose_copy,
    aten.tril,
    aten.triu,
    aten.unsafe_split,
    aten.unsqueeze_copy,
    aten.vdot,
    aten.zeros,
}

DECOMPOSITIONS = {
    op: fn
    for op, fn in decomposition_table.items()
    if isinstance(op, OpOverload) and op.overloadpacket in DECOMPOSED_OPS
}


def lookup_complex(
    func: OpOverload, *args: Any, **kwargs: Any
) -> Callable[..., Any] | None:
    """
    Lookup an impl from the table.

    Try the particular overload first, then the overload packet.

    If nothing is found, try the decompositions with both.
    """
    return COMPLEX_OPS_TABLE.get(
        func,
        COMPLEX_OPS_TABLE.get(
            func.overloadpacket,
            DECOMPOSITIONS.get(func, DECOMPOSITIONS.get(func.overloadpacket)),
        ),
    )


def is_complex(x: Any, /) -> bool:
    """Utility to detect if a given object is (known) to be complex."""
    return (isinstance(x, Tensor) and _is_complex(x)) or isinstance(x, complex)


@overload
def split_complex_arg(
    arg: Tensor | ComplexTensor,
) -> tuple[Tensor, Tensor]: ...


@overload
def split_complex_arg(
    arg: complex | Number,
) -> tuple[Number, Number]: ...


def split_complex_arg(
    arg: Tensor | ComplexTensor | complex | Number,
) -> tuple[Tensor, Tensor] | tuple[Number, Number]:
    """
    Split a complex argument into a real/imaginary component.

    If real, use zero for the imaginary part.
    """
    if isinstance(arg, ComplexTensor):
        return split_complex_tensor(arg)
    if isinstance(arg, Tensor):
        if is_complex(arg):
            return arg.real, arg.imag
        return arg, torch.zeros_like(arg)
    # TODO (hameerabbasi): Should there be a `torch.SymComplex`?
    if isinstance(arg, complex):
        return arg.real, arg.imag
    if isinstance(arg, float | torch.SymFloat):
        return arg, 0.0
    if isinstance(arg, int | torch.SymInt):
        return arg, 0
    if isinstance(arg, bool | torch.SymBool):
        return arg, False
    raise TypeError(f"Expected tensor or number got, {type(arg)}")


def split_complex_tensor(complex_tensor: ComplexTensor) -> tuple[Tensor, Tensor]:
    """Split a ComplexTensor into its real and imaginary parts."""
    return torch.resolve_neg(complex_tensor.re), torch.resolve_neg(complex_tensor.im)


def complex_to_real_dtype(dtype: torch.dtype) -> torch.dtype:
    """Convert a complex dtype to the dtype of its real part. Return other dtypes as-is."""
    return COMPLEX_TO_REAL.get(dtype, dtype)


def _get_op_name(op: OpType) -> str:
    """Get the op name from the op."""
    if isinstance(op, OpOverload):
        op = op.overloadpacket
    return str(op).split(".", 1)[1]


def is_binary_nonlinear_op(op: OpType) -> bool:
    if isinstance(op, OpOverload):
        op = op.overloadpacket
    return op in BINARY_NONLINEAR_OPS


def _get_func_name(op: OpType) -> str:
    """Get the name of the implementation function from the op."""
    return f"{_get_op_name(op)}_impl"


def register_error(
    op: OpType, exc_type: type[Exception] = NotImplementedError
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    msg = f"`aten.{_get_op_name(op)}` not implemented for `{ComplexTensor.__name__}`."

    def ordered_impl(*args: Any, **kwargs: Any) -> Never:
        raise exc_type(msg)

    func_name = _get_func_name(op)
    ordered_impl.__name__ = func_name
    ordered_impl.__qualname__ = func_name

    return register_force_test(op, ordered_impl)


def register_binary_nonlinear(
    op: OpType,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    """Register a "multiplication-style" op, e.g. aten.mul, aten.mm, ..."""
    BINARY_NONLINEAR_OPS.add(op)

    def impl(
        a: ComplexTensor, b: ComplexTensor, *args: Any, **kwargs: Any
    ) -> ComplexTensor:
        if isinstance(a, torch.Tensor):
            a = torch.resolve_conj(torch.resolve_neg(a))  # type: ignore[bad-assignment]
        if isinstance(b, torch.Tensor):
            b = torch.resolve_conj(torch.resolve_neg(b))  # type: ignore[bad-assignment]
        out_dt, (a, b) = promote_tensors(a, b)
        a_r, a_i = split_complex_arg(a)
        b_r, b_i = split_complex_arg(b)
        real = op(a_r, b_r, *args, **kwargs) - op(a_i, b_i, *args, **kwargs)
        imag = op(a_r, b_i, *args, **kwargs) + op(a_i, b_r, *args, **kwargs)
        return ComplexTensor(real, imag).to(out_dt)  # type: ignore[bad-return]

    func_name = _get_func_name(op)
    impl.__name__ = func_name
    impl.__qualname__ = func_name

    return register_complex(op, impl)


def register_simple(
    op: OpType,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]] | Callable[..., Any]:
    """Register an op which can be applied independently to the real and complex parts to get the result."""

    def impl(
        self: ComplexTensor, *args: Any, dtype: torch.dtype | None = None, **kwargs: Any
    ) -> ComplexTensor:
        x, y = split_complex_tensor(self)
        if dtype is not None and dtype not in COMPLEX_TO_REAL:
            raise RuntimeError(
                "Non-complex `dtype` specified, please write custom impl."
            )

        if dtype in COMPLEX_TO_REAL:
            if dtype is None:
                raise AssertionError("dtype must not be None when in COMPLEX_TO_REAL")
            kwargs["dtype"] = COMPLEX_TO_REAL[dtype]

        u = op(x, *args, **kwargs)
        v = op(y, *args, **kwargs)

        u_flat, u_spec = tree_flatten(u)
        v_flat, v_spec = tree_flatten(v)
        if u_spec != v_spec:
            raise AssertionError(f"Tree specs must match: {u_spec} != {v_spec}")
        out_flat = [
            ComplexTensor(ui, vi) for ui, vi in zip(u_flat, v_flat, strict=False)
        ]
        return tree_unflatten(out_flat, u_spec)

    func_name = _get_func_name(op)
    impl.__name__ = func_name
    impl.__qualname__ = func_name

    return register_complex(op, impl)


def _inductor_impl(op: OpOverload) -> Callable[..., Any]:
    out_names = [arg.name for arg in op._schema.arguments if arg.is_out]

    def impl(*args: Any, **kwargs: Any) -> Any:
        flat = tree_flatten((args, kwargs))[0]
        needs_grad = torch.is_grad_enabled() and any(
            isinstance(t, Tensor) and t.requires_grad for t in flat
        )
        if needs_grad and any(isinstance(t, ComplexTensor) for t in flat):
            raise NotImplementedError(
                f"`{op}` only supports `{InterleavedComplexTensor.__name__}` inputs "
                "that require grad."
            )
        outs = [kwargs[name] for name in out_names]
        args, kwargs = tree_map(_as_interleaved, (args, kwargs))
        # Inductor IR drops conj/neg bits, but some kernels (e.g. `linalg_solve_triangular`)
        # choose their output strides based on them.
        args, kwargs = tree_map_only(
            Tensor, lambda t: torch.resolve_neg(torch.resolve_conj(t)), (args, kwargs)
        )
        # `__torch_dispatch__` runs with the Conjugate/Negative fallbacks excluded, but
        # native kernels may create conj/neg views internally and rely on them.
        with (
            torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.Conjugate, False),
            torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.Negative, False),
        ):
            ret = op(*args, **kwargs)
        if not out_names:
            return tree_map(lambda r: _as_complex_tensor(r, needs_grad), ret)

        # `ComplexTensor` destinations were replaced by interleaved temporaries above.
        for out, name in zip(outs, out_names, strict=True):
            if out is not (ret := kwargs[name]):
                if out.shape != ret.shape:
                    out.resize_(ret.shape)
                out.copy_(ret)
        return outs[0] if len(outs) == 1 else tuple(outs)

    func_name = _get_func_name(op)
    impl.__name__ = func_name
    impl.__qualname__ = func_name

    return impl


INDUCTOR_OVERLOADS: set[OpOverload] = set()


def register_inductor(op: OpOverloadPacket) -> Callable[..., Any]:
    """Run every overload of `op` on interleaved inputs, writing `out=` results back."""
    impls = {}
    for name in op.overloads():
        overload = getattr(op, name)
        INDUCTOR_OVERLOADS.add(overload)
        impls[name] = register_force_test(overload, _inductor_impl(overload))
    return impls["default"]


def _as_complex_tensor(
    arg: Tensor | Any, interleaved: bool = False
) -> Tensor | ComplexTensor | InterleavedComplexTensor | Any:
    """Convert a Tensor with complex dtypes to a ComplexTensor. Pass along other args as-is."""
    if (
        not isinstance(arg, ComplexTensor | InterleavedComplexTensor)
        and isinstance(arg, Tensor)
        and arg.dtype in COMPLEX_TO_REAL
    ):
        if interleaved:
            return InterleavedComplexTensor(arg)
        return ComplexTensor.from_interleaved(arg)
    return arg


def _as_interleaved(arg: ComplexTensor | Any) -> Tensor | Any:
    """Convert a ComplexTensor to a Tensor with a complex dtype. Pass other arguments as-is."""
    if isinstance(arg, ComplexTensor | InterleavedComplexTensor):
        return arg.as_interleaved()
    return arg


class WrapComplexMode(TorchDispatchMode):
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}
        args = tree_map(_as_complex_tensor, args)
        kwargs = tree_map(_as_complex_tensor, kwargs)
        if func in REAL_TO_COMPLEX_OPS:
            impl = lookup_complex(func, *args, **kwargs)
            if impl is not None:
                return tree_map(_as_complex_tensor, impl(*args, **kwargs))
        return tree_map(_as_complex_tensor, func(*args, **kwargs))


class ComplexTensorMode(TorchDispatchMode):
    _compile: bool

    """ A TorchDispatchMode to replace any Tensor that has a complex dtype with a ComplexTensor for the computation. """

    def __init__(self, _dispatch_key: Any = None, *, _compile: bool = False) -> None:
        """Initialize a ComplexTensorMode.

        Args:
            _dispatch_key: passed on to TorchDispatchMode
            _compile: Compile the op before the computation
        """
        super().__init__(_dispatch_key)
        self._compile = _compile

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        # TODO (hameerabbasi): Test perf with `_compile` set to `True`
        if self._compile:
            func = torch.compile(func)  # type: ignore[bad-assignment]

        args = tree_map(_as_complex_tensor, args)
        kwargs = tree_map(_as_complex_tensor, kwargs)

        return tree_map(_as_interleaved, func(*args, **kwargs))
