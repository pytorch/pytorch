# Owner(s): ["module: inductor"]
"""Comparison and fallback-observation helpers shared by Inductor strict-numerics tests."""

import contextlib
from collections.abc import Iterator
from typing import Any
from unittest import mock

import torch
from torch.utils._pytree import tree_leaves, tree_map_only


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


def strict_equal(actual: Any, expected: Any) -> bool:
    """`assert_strict_equal` as a predicate that also requires matching devices."""
    try:
        assert_strict_equal(actual, expected, check_device=True)
    # assert_close raises TypeError for mismatched leaf types such as a tensor and an int.
    except (AssertionError, TypeError):
        return False
    return True


def diff_kind(actual: Any, expected: Any) -> str:
    """Classify a strict mismatch: "value" if any leaf differs in value, else "shape"
    (structure, None placement, dtype or shape)."""
    actual_leaves = tree_leaves(actual, is_leaf=lambda x: x is None)
    expected_leaves = tree_leaves(expected, is_leaf=lambda x: x is None)
    if len(actual_leaves) != len(expected_leaves):
        return "shape"
    kinds = set()
    for a, b in zip(actual_leaves, expected_leaves, strict=True):
        if (a is None) != (b is None) or isinstance(a, torch.Tensor) != isinstance(
            b, torch.Tensor
        ):
            kinds.add("shape")
        elif isinstance(a, torch.Tensor) and (a.dtype != b.dtype or a.shape != b.shape):
            kinds.add("shape")
        elif not strict_equal(a, b):
            kinds.add("value")
    return "value" if "value" in kinds or not kinds else "shape"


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
