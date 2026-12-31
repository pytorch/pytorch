"""
NumpyVariable, for functions and dtypes of the numpy module, which Dynamo
traces through their torch._numpy equivalents, and NumpyDTypeVariable, for
numpy.dtype instances.
"""

import enum
import functools
import types
from types import BuiltinFunctionType
from typing import Any, cast, TYPE_CHECKING

import torch._numpy as tnp

from .. import config, graph_break_hints
from ..exc import unimplemented
from ..utils import check_unspec_or_constant_args, proxy_args_kwargs
from .base import AsPythonConstantNotImplementedError, VariableTracker
from .constant import ConstantVariable
from .misc import ConstantLikeVariable


if TYPE_CHECKING:
    # numpy is an optional runtime dependency, so it is only imported for the
    # dtype annotation below.
    import numpy as np

    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


@functools.lru_cache(maxsize=1)
def get_np_to_tnp_map() -> dict[types.BuiltinFunctionType, types.FunctionType]:
    """
    This generates a mapping from numpy modules to their torch._numpy
    modules equivalents.
    """
    from ..utils import NP_TO_TNP_MODULE

    np_fn_to_tnp_fn = {}

    for np_mod, tnp_mod in NP_TO_TNP_MODULE.items():
        for fn_name, tnp_fn in tnp_mod.__dict__.items():
            if callable(tnp_fn):
                # some internal details do leak from tnp
                # which are not part of numpy API.
                if np_fn := getattr(np_mod, fn_name, None):
                    np_fn_to_tnp_fn[np_fn] = tnp_fn

    return np_fn_to_tnp_fn


@functools.lru_cache(maxsize=1)
def get_tnp_to_np_map() -> dict[types.FunctionType, types.BuiltinFunctionType]:
    """
    This is just the reverse mapping of get_np_to_tnp_map() - mapping from
    torch._numpy modules to numpy equivalents.
    """
    m = get_np_to_tnp_map()
    return {v: k for k, v in m.items()}


class NumpyVariable(VariableTracker):
    """
    Wrapper around `numpy.*`. Currently, is able to trace a small subset of numpy functions as well as numpy dtypes.
    """

    constant_fold_functions = (tnp.issubdtype,)

    def __init__(self, value: object, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        # NumpyVariable wraps singleton numpy module attrs (dtypes, ufuncs,
        # constants); compare by the backed value for eq/ne, else NotImplemented.
        if op not in ("__eq__", "__ne__") or not hasattr(other, "value"):
            return ConstantVariable.create(NotImplemented)
        result = (
            self.value == other.value if op == "__eq__" else self.value != other.value
        )
        return ConstantVariable.create(result)

    @classmethod
    def can_constant_fold_through(cls, fn: types.FunctionType) -> bool:
        mod = fn.__module__.split(".")
        if len(mod) < 2:
            raise AssertionError(
                f"Expected module path with at least 2 parts, got {mod}"
            )
        if mod[:2] != ["torch", "_numpy"]:
            raise AssertionError(
                f"Expected torch._numpy module, got {'.'.join(mod[:2])}"
            )
        return fn in cls.constant_fold_functions

    @staticmethod
    def produces_constant_collection(fn: types.FunctionType) -> bool:
        mod = fn.__module__.split(".")
        if len(mod) < 2:
            raise AssertionError(
                f"Expected module path with at least 2 parts, got {mod}"
            )
        if mod[:2] != ["torch", "_numpy"]:
            raise AssertionError(
                f"Expected torch._numpy module, got {'.'.join(mod[:2])}"
            )
        return fn in np_constant_collection_functions

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not config.trace_numpy:
            unimplemented(
                gb_type="attempted to trace numpy function with config.trace_numpy=False",
                context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs}",
                explanation=f"Attempted to trace numpy function {self.value} "
                "while `torch._dynamo.config.trace_numpy` was set to False.",
                hints=[
                    "Set `torch._dynamo.config.trace_numpy` to True to trace numpy functions.",
                ],
            )

        from ..utils import numpy_to_tensor_wrapper
        from .tensor import NumpyNdarrayVariable

        func = get_np_to_tnp_map().get(cast(BuiltinFunctionType, self.value))
        if func is None:
            unimplemented(
                gb_type="attempted to trace numpy function unsupported by PyTorch",
                context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                explanation=f"Can't find numpy numpy function {self.value} in torch._numpy.",
                hints=[
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # We are dealing with a function that produces a const collection type (np.dtype, np.iinfo/np.finfo)
        if func is None:
            raise AssertionError(
                f"Could not find torch._numpy equivalent for {self.value}"
            )
        if self.produces_constant_collection(func):
            try:
                return VariableTracker.build(
                    tx,
                    self.as_python_constant()(
                        *[x.as_python_constant() for x in args],
                        **{k: v.as_python_constant() for k, v in kwargs.items()},
                    ),
                )
            except AsPythonConstantNotImplementedError:
                unimplemented(
                    gb_type="numpy function that produces a const collection type encountered non-const arguments",
                    context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                    explanation=f"numpy function {self.value} that produces a const collection type "
                    "(e.g. np.dtype, np.iinfo/np.finfo) "
                    "received arguments that are not constant.",
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )
        else:
            if (
                func.__module__ == "torch._numpy.random"
                and config.use_numpy_random_stream
            ):
                unimplemented(
                    gb_type="attempted to trace torch._numpy.random function with config.use_numpy_random_stream=True",
                    context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs} (corresponding torch function: {func})",
                    explanation=f"Attempted to trace {self.value} when `torch._dynamo.config.use_numpy_random_stream` "
                    "is set to True.",
                    hints=[
                        "Set `torch._dynamo.config.use_numpy_random_stream` to False.",
                        f"Avoid calling {self.value}.",
                    ],
                )

            args, kwargs = NumpyNdarrayVariable.patch_args(func.__name__, args, kwargs)

            if self.can_constant_fold_through(func) and (
                check_unspec_or_constant_args(args, kwargs)
            ):
                # constant fold
                return VariableTracker.build(
                    tx,
                    self.as_python_constant()(
                        *[x.as_python_constant() for x in args],
                        **{k: v.as_python_constant() for k, v in kwargs.items()},
                    ),
                )

            # TODO Add all the functions that go from constants to constants to can_constant_fold_through
            proxy = tx.output.create_proxy(
                "call_function",
                numpy_to_tensor_wrapper(func),
                *proxy_args_kwargs(args, kwargs),
            )
            return NumpyNdarrayVariable.create(tx, proxy)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        unimplemented(
            gb_type="attempted to trace numpy.* function as a method",
            context=f"numpy function: {self.value}, args: {args}, kwargs: {kwargs}",
            explanation="Tracing numpy.* functions as methods is not supported.",
            hints=[
                *graph_break_hints.DIFFICULT,
            ],
        )

    def as_python_constant(self) -> BuiltinFunctionType:
        # The declared type is what callers rely on (they call the result), but
        # the builder also routes numpy dtypes and `np._CopyMode` here, so this
        # is a widening the annotation already claimed before `value` was typed.
        return cast(BuiltinFunctionType, self.value)

    def as_proxy(self) -> Any:
        if config.trace_numpy:
            if isinstance(self.value, enum.EnumType):
                # This is mostly for np._CopyMode
                return self.value
            if isinstance(self.value, type):
                # This handles numpy dtype attributes such as np.float32
                # We return a string as we don't want to serialize non-PyTorch objects in the output FX graph
                # In torch/_numpy we normalize strings to their dtypes when the input is a dtype, as NumPy does
                return self.value.__name__

        return super().as_proxy()


class NumpyDTypeVariable(ConstantLikeVariable):
    def as_proxy(self) -> str:
        """Similar to how numpy dtype descriptors (e.g. np.float32 ) are handled by NumpyVariable:

        np.dtype() objects are serialized as strings, torch._numpy wrappers will normalize to the torch dtype.
        This also handles unsupported things nicely (i.e. structured arrays and object arrays).
        """
        # All three construction paths produce a real numpy.dtype:
        # NumpyVariable.call_function, builder.py's
        # is_numpy_dtype branch, and ConstantLikeVariable.tp_getattro_impl's
        # isinstance(result, self.np_dtype) branch.
        dtype = cast("np.dtype[Any]", self.value)
        # .type.__name__ / .name drop endianness. Non-native byte order must
        # not be lowered to a native scalar name (silent correctness bug).
        if not dtype.isnative:
            unimplemented(
                gb_type="numpy.dtype with non-native byte order",
                context=f"as_proxy {dtype!r}",
                explanation=(
                    "torch.compile cannot preserve numpy.dtype byte order when "
                    f"lowering {dtype!r} into the FX graph. Using the scalar "
                    "type name would silently change results for endian-sensitive "
                    "ops such as astype/view."
                ),
                hints=[
                    "Use a native-endian dtype inside the compiled region.",
                    "Move the endian-sensitive cast/view outside torch.compile.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        return dtype.type.__name__


np_constant_collection_functions = frozenset((tnp.finfo, tnp.iinfo, tnp.dtype))
