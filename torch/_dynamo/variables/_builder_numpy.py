"""
How VariableBuilder wraps sourced NumPy objects: arrays, and NumPy functions,
classes, dtypes and type infos. `VariableBuilder._wrap` decides which function
to call.
"""

import inspect
import re
import types
from typing import Any

from torch._dynamo.utils import get_display_name_no_user_code

from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import AttrSource, NumpyTensorSource
from ..utils import istype
from ._builder_automatic_dynamic import wrap_to_fake_tensor_and_record
from .base import VariableTracker
from .builder import (
    cache_real_value_when_export,
    GraphArg,
    np,
    VariableBuilder,
    wrap_fx_proxy_cls,
)
from .lazy import LazyVariableTracker
from .misc import ConstantLikeVariable, NumpyDTypeVariable, NumpyVariable
from .tensor import NumpyNdarrayVariable
from .torch_function import torch_function_mode_stack_state_mgr


def wrap_numpy_ndarray(builder: VariableBuilder, value: Any) -> VariableTracker:
    if np is None:
        raise AssertionError("numpy must be available to wrap ndarray")
    if not isinstance(value, np.ndarray):
        raise AssertionError(f"Expected np.ndarray, got {type(value)}")

    source = NumpyTensorSource(builder.get_source())

    from torch._numpy import _util

    readonly = not value.flags.writeable
    if readonly:
        try:
            value.flags.writeable = True
        except ValueError:
            # One can not easily make nditer elements writable,
            # but warning is not the end of the world
            if not isinstance(value.base, np.nditer):
                raise AssertionError(
                    f"Expected np.nditer base, got {type(value.base)}"
                ) from None
    tensor_value = None
    with torch_function_mode_stack_state_mgr.temp_restore_stack():
        try:
            tensor_value = _util._try_convert_to_tensor(value)
            if readonly:
                from torch._prims_common import clone_preserve_strides

                tensor_value = clone_preserve_strides(tensor_value)
        except NotImplementedError as e:
            # failed to convert to tensor, graph break
            unimplemented(
                gb_type="failed to convert numpy.ndarray to Tensor",
                context=str(value),
                explanation="Exception encountered when attempting to convert numpy.ndarray to Tensor",
                hints=[],
                from_exc=e,
            )
    if tensor_value is None:
        raise AssertionError("Failed to convert numpy ndarray to tensor")

    # We do this because we want the full behavior of guarding the numpy ndarray as if it were
    # a tensor. It's a little annoying to make a VT to throw out, but there's so many side effects here
    # that there's not another great way to do this atm.
    # This creates the right graphargs, as well as registration for guards in tensor names and shape env.
    LazyVariableTracker.realize_all(VariableBuilder(builder.tx, source)(tensor_value))
    example_value = wrap_to_fake_tensor_and_record(
        tensor_value,
        tx=builder.tx,
        is_tensor=False,
        source=source,
    )
    proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(tensor_value),
        example_value,
        source=source,
    )
    cache_real_value_when_export(builder.tx, proxy, tensor_value)
    options = {"source": source}
    numpy_ndarray_variable = wrap_fx_proxy_cls(
        target_cls=NumpyNdarrayVariable,
        tx=builder.tx,
        proxy=proxy,
        example_value=example_value,
        subclass_type=None,
        **options,
    )

    builder.tx.output.input_source_to_var[source] = numpy_ndarray_variable
    # type: ignore[attr-defined]
    example_value = numpy_ndarray_variable.proxy.node.meta["example_value"]

    # pass_arg_as_tensor should be true because we are wrapping a np.ndarray as argument input, and it needs to be
    # converted to a tensor.
    grapharg = GraphArg(
        source,
        tensor_value,
        pass_arg_as_tensor=True,
        fake_tensor=example_value,
        is_tensor=True,
        example_strong_ref=tensor_value,
    )
    proxy.node.meta["grapharg"] = grapharg

    # TODO - Why do we need to set the source of the np ndarray vt back to
    # original source. Many tests fails.
    numpy_ndarray_variable.source = builder.source

    return numpy_ndarray_variable


def wrap_numpy_object(builder: VariableBuilder, value: Any) -> VariableTracker:
    if not np:
        raise AssertionError("numpy must be available for numpy tracing")
    if istype(value, types.MethodType):
        # Don't guard on cython functions as they don't change ids
        if inspect.isfunction(value.__func__):
            install_guard(
                AttrSource(builder.source, "__func__").make_guard(
                    GuardBuilder.CLOSURE_MATCH
                ),
                recompile_hint=(
                    f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the NumPy "
                    f"method `{get_display_name_no_user_code(value)}`. Rebinding it to another NumPy "
                    "operation changes the compiled graph."
                ),
            )
    elif inspect.isclass(value):
        builder.install_guards(
            GuardBuilder.CLASS_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the exact NumPy "
                f"class `{get_display_name_no_user_code(value)}`. Using a different class "
                "changes the operation or dtype behavior."
            ),
        )
    elif inspect.isfunction(value):
        builder.install_guards(
            GuardBuilder.CLOSURE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the NumPy "
                f"function `{get_display_name_no_user_code(value)}`. Replacing it with a "
                "different function changes which operation the "
                "compiled graph runs."
            ),
        )
    elif callable(value):
        builder.install_guards(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the NumPy "
                f"callable `{get_display_name_no_user_code(value)}`. Replacing it with a different "
                "callable changes which operation the compiled graph "
                "runs."
            ),
        )
    else:
        builder.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a "
                f"`{get_display_name_no_user_code(value)}`. Passing a different NumPy "
                "type changes how the value is interpreted."
            ),
        )
    return NumpyVariable(value, source=builder.source)


def wrap_numpy_dtype(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.ID_MATCH,
        recompile_hint=(
            f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the NumPy dtype "
            f"`{get_display_name_no_user_code(value)}`. Passing a different dtype changes the traced "
            "operation and result."
        ),
    )
    return NumpyDTypeVariable(value, source=builder.source)


def wrap_numpy_type_info(builder: VariableBuilder, value: Any) -> VariableTracker:
    if isinstance(value, np.iinfo):
        builder.install_guards(
            GuardBuilder.TYPE_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as a NumPy "
                f"`{get_display_name_no_user_code(value)}`. Passing a different "
                "type-info object changes how NumPy type metadata are read."
            ),
        )
        dt_source = AttrSource(builder.source, "dtype")
        install_guard(
            dt_source.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                f"Dynamo traced the dtype of `{strip_local_scope(builder.source.name)}` as "
                f"`{get_display_name_no_user_code(value.dtype)}`. A different dtype changes the "
                "type metadata used by the compiled graph."
            ),
        )
    else:
        builder.install_guards(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                f"Dynamo traced `{strip_local_scope(builder.source.name)}` as the NumPy "
                f"type-info object `{get_display_name_no_user_code(value)}`. Replacing "
                "it changes the metadata and limits available to the "
                "compiled graph."
            ),
        )
    return ConstantLikeVariable(value, source=builder.source)
