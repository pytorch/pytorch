import contextlib
from collections.abc import Iterator
from typing import Any
from unittest import mock

import torch
from torch.utils._pytree import tree_map_only


def _comparable(t: torch.Tensor) -> torch.Tensor:
    t = t.resolve_conj().resolve_neg()
    return torch.view_as_real(t) if t.is_complex() else t


def assert_strict_equal(
    actual: Any, expected: Any, *, check_device: bool = False
) -> None:
    """Require equal structure, dtypes, shapes, NaN positions and exact values.

    All NaNs compare equal and -0 equals +0. Complex values are compared per
    component, so a NaN in the real part does not match a NaN in the imaginary part.
    """
    torch.testing.assert_close(
        tree_map_only(torch.Tensor, _comparable, actual),
        tree_map_only(torch.Tensor, _comparable, expected),
        rtol=0,
        atol=0,
        equal_nan=True,
        check_device=check_device,
    )


@contextlib.contextmanager
def native_fallbacks() -> Iterator[list[Any]]:
    """Record every FallbackKernel and InplaceCopyFallback node as it is code-generated."""
    from torch._inductor import ir

    kernels: list[Any] = []
    with contextlib.ExitStack() as stack:
        for cls in (ir.FallbackKernel, ir.InplaceCopyFallback):

            def codegen(kernel, wrapper, _original=cls.codegen):
                kernels.append(kernel)
                return _original(kernel, wrapper)

            stack.enter_context(mock.patch.object(cls, "codegen", codegen))
        yield kernels


def fallback_ops(kernels: list[Any]) -> list[str]:
    """Operator names of recorded fallbacks, excluding copies and ComplexView reinterpretations."""
    from torch._inductor import ir

    names = []
    for kernel in kernels:
        if not isinstance(kernel, (ir.InplaceCopyFallback, ir.ComplexView)):
            names.append(str(kernel.op_overload))
    return names
