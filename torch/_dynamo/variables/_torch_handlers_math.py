"""
Handlers for Python's ``math`` module.
"""

import math
from typing import TYPE_CHECKING

import torch

from .. import polyfills, variables
from ..exc import raise_type_error
from ..utils import check_positional, check_unspec_or_constant_args, no_keywords
from . import UserDefinedObjectVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .lists import ListVariable
from .object_protocol import pynumber_index
from .torch import _create_internal_torch_function
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(math.ceil)
def handle_ceil(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    from .object_protocol import pyfloat_as_double

    no_keywords(tx, "math.ceil", kwargs)
    if len(args) != 1:
        raise_type_error(
            tx, f"math.ceil() takes exactly one argument ({len(args)} given)"
        )
    (arg,) = args
    if not isinstance(arg, variables.UserDefinedObjectVariable):
        return None

    result = arg._maybe_call_special(tx, "__ceil__", [])
    if result is not None:
        return result

    return self.call_function(tx, [pyfloat_as_double(tx, arg)], {})


@register(math.floor)
def handle_floor(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    from .object_protocol import pyfloat_as_double

    no_keywords(tx, "math.floor", kwargs)
    if len(args) != 1:
        raise_type_error(
            tx, f"math.floor() takes exactly one argument ({len(args)} given)"
        )
    (arg,) = args
    if not isinstance(arg, variables.UserDefinedObjectVariable):
        return None

    result = arg._maybe_call_special(tx, "__floor__", [])
    if result is not None:
        return result

    return self.call_function(tx, [pyfloat_as_double(tx, arg)], {})


@register(math.trunc)
def handle_trunc(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    no_keywords(tx, "math.trunc", kwargs)
    if len(args) != 1:
        raise_type_error(
            tx, f"math.trunc() takes exactly one argument ({len(args)} given)"
        )
    (arg,) = args
    if not isinstance(arg, variables.UserDefinedObjectVariable):
        return None

    result = arg._maybe_call_special(tx, "__trunc__", [])
    if result is None:
        raise_type_error(
            tx, f"type {arg.python_type_name()} doesn't define __trunc__ method"
        )
    return result


@register(math.atan2, math.copysign, math.remainder)
def handle_math_2(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    # Mirrors CPython's shared math_2 argument conversion.
    # https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Modules/mathmodule.c#L1035-L1068
    from .object_protocol import pyfloat_as_double

    # CPython uses the qualified name when rejecting keyword arguments,
    # while FUNC2 passes the bare name to _PyArg_CheckPositional.
    name = self.value.__name__
    no_keywords(tx, f"math.{name}", kwargs)
    check_positional(tx, name, len(args), 2, 2)
    if not any(isinstance(arg, variables.UserDefinedObjectVariable) for arg in args):
        return None

    converted = [pyfloat_as_double(tx, arg) for arg in args]
    return self.call_function(tx, converted, {})


@register(math.radians)
def handle_radians(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    if not check_unspec_or_constant_args(args, kwargs):
        # Use polyfill to convert math.radians(x) into math.pi * x / 180.0
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.radians),
            list(args),
            kwargs,
        )


if hasattr(math, "sumprod"):  # Python 3.12+

    @register(math.sumprod)
    def handle_sumprod(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        no_keywords(tx, "math.sumprod", kwargs)
        check_positional(tx, "sumprod", len(args), 2, 2)
        if check_unspec_or_constant_args(args, kwargs):
            return None
        # Lists/tuples with any non-constant element use plain accumulation
        # for the whole call. Other iterables are materialized first so
        # lists of constants still fold with CPython's float path.
        if all(isinstance(a, (ListVariable, TupleVariable)) for a in args):
            fn = polyfills.sumprod_generic
        else:
            fn = polyfills.sumprod
        return tx.inline_user_function_return(
            VariableTracker.build(tx, fn), list(args), {}
        )


if hasattr(math, "fma"):  # Python 3.13+

    @register(math.fma)
    def handle_fma(
        self,
        tx: "InstructionTranslatorBase",
        *args: VariableTracker,
        **kwargs: VariableTracker,
    ) -> VariableTracker | None:
        if len(args) != 3 or kwargs:
            return None

        if all(arg.is_tensor() for arg in args):
            x, y, z = args
            addcmul_fn = _create_internal_torch_function(torch.addcmul)
            return addcmul_fn.call_function(tx, [z, x, y], {})

        # Use math.fma if constants
        return None


@register(math.gcd)
def handle_gcd(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    if kwargs or not any(isinstance(arg, UserDefinedObjectVariable) for arg in args):
        return None

    return self.call_function(tx, [pynumber_index(tx, arg) for arg in args], {})


@register(math.lcm)
def handle_lcm(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    if kwargs or not any(isinstance(arg, UserDefinedObjectVariable) for arg in args):
        return None

    return self.call_function(tx, [pynumber_index(tx, arg) for arg in args], {})
