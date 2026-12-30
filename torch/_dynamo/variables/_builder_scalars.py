"""
How VariableBuilder wraps sourced numbers that become graph inputs: ints as
SymInts, floats as SymFloats, other unspecialized primitives as tensors, and
SymInts, SymBools, dynamic scalars and IntWrappers given as inputs. The methods
`wrap_symint`, `wrap_symfloat` and `wrap_unspecialized_primitive` of
VariableBuilder call the functions of the same name here, and
`VariableBuilder._wrap` calls the others.
"""

import math
import re
from typing import Any

import sympy

import torch
from torch import SymInt
from torch._dynamo.utils import get_metrics_context, set_feature_use
from torch._guards import TracingContext
from torch._subclasses.fake_tensor import is_fake, maybe_get_fake_mode
from torch.fx.experimental._dynamism import normalize_source_name
from torch.fx.experimental.sym_node import _DynamicScalar, DynamicInt
from torch.fx.experimental.symbolic_shapes import (
    _constrain_range_for_size,
    DimDynamic,
    RelaxedUnspecConstraint,
    SymIntSymbolicContext,
    TrackedFake,
)

from .. import config, graph_break_hints
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..pgo import auto_dynamic, FrameStateSizeEntry, process_automatic_dynamic
from ..source import (
    ConvertIntSource,
    DynamicScalarSource,
    FloatTensorSource,
    is_constant_source,
    LocalSource,
    RandomValueSource,
)
from ..utils import proxy_args_kwargs
from ._builder_automatic_dynamic import (
    get_automatic_dynamic_shapes_mark_as,
    wrap_to_fake_tensor_and_record,
)
from .base import VariableTracker
from .builder import (
    _is_dim_dynamic_from_source_dynamism,
    _SCALAR_TENSOR_RECOMPILE_HINT,
    _SOURCE_LIST_RECOMPILE_HINT,
    cache_real_value_when_export,
    GraphArg,
    log,
    symbolic_shape_log,
    VariableBuilder,
    wrap_fx_proxy,
    wrap_fx_proxy_cls,
)
from .constant import ConstantVariable
from .tensor import SymNodeVariable, UnspecializedPythonVariable


def wrap_symint(
    builder: VariableBuilder,
    value: int,
    dynamism: DimDynamic | None = None,
    context: SymIntSymbolicContext | None = None,
) -> VariableTracker:
    if type(value) is not int:
        raise AssertionError(f"Expected exact int type, got {type(value)}")

    if builder.name in builder.tx.output.unspec_variable_map:
        return builder.tx.output.unspec_variable_map[builder.name]

    shape_env = builder.tx.output.shape_env
    frame_state_entry: FrameStateSizeEntry | None = None
    if TracingContext.get().force_unspec_int_unbacked_size_like:
        wrapped_value = shape_env.create_unbacked_symint()
        _constrain_range_for_size(wrapped_value)
        builder.tx.output.tracked_fakes.append(
            TrackedFake(wrapped_value, builder.source, None)
        )

    # NB: We do not do float.  For motivation, see
    # https://docs.google.com/document/d/1INSCdYu1PxXcr43HrD82OudeEuS-qxQe1yZmLg2wy6A/edit
    # but the general idea is that we generate kernels that can
    # take unspecialized floats and use them in sizevar computation
    elif not is_constant_source(builder.get_source()):
        if dynamism is None and torch._dynamo.config.specialize_int:
            # If specialize_int is False, also return
            # a constant (but this should have been handled
            # in the caller, TBH). But if `dynamism` is set, then actually
            # turn it into a symint
            builder.install_guards(GuardBuilder.CONSTANT_MATCH)
            return ConstantVariable.create(value=value, source=builder.source)

        name = builder.source.name

        frame_state_entry = process_automatic_dynamic(
            builder.tx,
            name,
            FrameStateSizeEntry.make_scalar(value),
            is_unspecialized_nn_module=builder.source.guard_source.is_unspecialized_nn_module(),
        )

        # TODO: This should be dynamic, as we in general do not
        # know if bare integers are actually going to be sizevars
        # and it is inappropriate to eagerly duck size them with
        # real sizevars
        normalized_source_name = normalize_source_name(builder.source.name)

        if dynamism is not None:
            dynamic_dim = dynamism
        elif (
            config.automatic_dynamic_shapes and frame_state_entry.scalar is auto_dynamic
        ):
            set_feature_use("dynamo.automatic_dynamic_shapes", True)
            dynamic_dim = get_automatic_dynamic_shapes_mark_as()
        elif (
            _is_dim_dynamic_from_source_dynamism(
                builder.source, normalized_source_name, 0
            )
        ) or not config.assume_static_by_default:
            symbolic_shape_log.info(
                "marking %s as dynamic (from assume_static_by_default = False)",
                name,
            )
            dynamic_dim = DimDynamic.DYNAMIC
        else:  # assume_static_by_default
            # TODO: dynamic_dim = DimDynamic.STATIC should work but
            # for some reason it doesn't
            if frame_state_entry.scalar is auto_dynamic:
                set_feature_use("dynamo.automatic_dynamic_shapes", False)
            builder.install_guards(
                GuardBuilder.CONSTANT_MATCH,
                recompile_hint=(
                    f"Dynamo specialized the integer `{strip_local_scope(builder.source.name)}` to "
                    f"`{value!r}` because unmarked integers are static by "
                    "default. Use `torch.compile(dynamic=True)`, mark this "
                    "source with `torch.compiler.config.dynamic_sources` or "
                    "`torch.compiler.config.unbacked_sources`, or declare a "
                    "varying integer input with an IntVar/SymInt in "
                    "`dynamic_shapes` to make it symbolic. "
                    + (
                        "Automatic dynamic shapes can promote it after a "
                        "changed value, requiring an initial recompile."
                        if config.automatic_dynamic_shapes
                        else "Automatic dynamic shapes are disabled for this compile."
                    )
                    + _SOURCE_LIST_RECOMPILE_HINT
                    + _SCALAR_TENSOR_RECOMPILE_HINT
                ),
            )
            return ConstantVariable.create(value=value)

        excluded_scalar = (
            frame_state_entry.excluded_scalar
            if config.automatic_dynamic_exclusion_guard
            and frame_state_entry is not None
            else None
        )
        wrapped_value = shape_env.create_unspecified_symint_and_symbol(
            value,
            source=builder.source,
            dynamic_dim=dynamic_dim,
            excluded_value=excluded_scalar,
        )
        if not isinstance(wrapped_value, SymInt):
            raise AssertionError(f"Expected SymInt, got {type(wrapped_value)}")

        builder.tx.output.tracked_fakes.append(
            TrackedFake(wrapped_value, builder.source, context)
        )
    else:
        if not is_constant_source(builder.get_source()):
            raise AssertionError(
                f"Expected constant source, got {builder.get_source()}"
            )
        # TODO: Do I actually need guard for constant source?
        builder.install_guards(GuardBuilder.CONSTANT_MATCH)
        return ConstantVariable.create(value=value, source=builder.source)

    if isinstance(builder.get_source(), RandomValueSource):
        raise AssertionError("RandomValueSource is not supported for symint wrapping")
    install_guard(
        builder.get_source().make_guard(GuardBuilder.TYPE_MATCH),
        recompile_hint=(
            f"Dynamo wrapped `{strip_local_scope(builder.source.name)}` as a symbolic integer and "
            "guards that it remains an int. Changing the Python type changes "
            "graph construction and forces a recompile; changing only the "
            "integer value does not fail this guard. If tensor semantics are "
            "acceptable, pass a tensor instead."
        ),
    )

    options = {"source": builder.get_source()}

    proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(wrapped_value),
        wrapped_value,
        source=builder.get_source(),
    )

    sym_expr = wrapped_value.node.expr
    if not isinstance(sym_expr, sympy.Symbol):
        raise AssertionError(f"{sym_expr} is not a basic Symbol.")
    builder.tx.output.root_tracer.bound_symbols[sym_expr] = proxy
    unspec_var = SymNodeVariable.create(builder.tx, proxy, wrapped_value, **options)
    # type: ignore[assignment]
    builder.tx.output.unspec_variable_map[builder.name] = unspec_var

    if not is_constant_source(builder.get_source()):
        proxy.node.meta["grapharg"] = GraphArg(
            builder.get_source(),
            wrapped_value,
            pass_arg_as_tensor=False,
            fake_tensor=None,
            is_tensor=False,
            example_strong_ref=wrapped_value,
        )

    return unspec_var


def wrap_symfloat(builder: VariableBuilder, value: float) -> VariableTracker:
    # SymFloat wrapping is special.  We first wrap it in the same way we
    # do an unspecialized primitive, and then we item() it into a
    # SymFloat.  Removal of the item() call is left to a later FX pass,
    # mostly because that pass is more easily done after we have lowered
    # to ATen ops.  (Dynamo doesn't do decomposition right now).

    if builder.name in builder.tx.output.unspec_variable_map:
        return builder.tx.output.unspec_variable_map[builder.name]

    frame_state_entry = process_automatic_dynamic(
        builder.tx,
        builder.source.name,
        # type: ignore[arg-type]
        FrameStateSizeEntry.make_scalar(value),
        is_unspecialized_nn_module=builder.source.guard_source.is_unspecialized_nn_module(),
    )

    # NB: we specialize on nan input, because our guard modeling in
    # ShapeEnv cannot deal with nan
    if (
        torch._dynamo.config.specialize_float
        or is_constant_source(builder.get_source())
        or math.isnan(value)
        or math.isinf(value)
        # We don't support cudagraphs for now. Without this cudagraphs
        # break because they expect all cuda inputs but our tensorified
        # float will be a f64[] cpu tensor. Fixes the following test
        # when specialize_float=False
        # python test/inductor/test_compiled_optimizers.py CompiledOptimizerTests.test_rmsprop_weight_decay_maximize_capturable_cuda
        or torch._inductor.config.triton.cudagraphs
        or (
            config.assume_static_by_default
            and frame_state_entry.scalar is not auto_dynamic
        )
    ):
        builder.install_guards(
            GuardBuilder.CONSTANT_MATCH,
            recompile_hint=(
                f"Dynamo specialized the float `{strip_local_scope(builder.source.name)}` to "
                f"`{value!r}` because it is static on this path "
                "(float specialization, NaN/Infinity, cudagraphs, or "
                "static-by-default). Set "
                "`torch._dynamo.config.specialize_float=False` and use "
                "`torch.compile(dynamic=True)` to request symbolic tracing "
                "from the first compile for finite Python floats. "
                + (
                    "Automatic dynamic shapes can promote finite values "
                    "after a changed value, requiring an initial recompile. "
                    if config.automatic_dynamic_shapes
                    else "Automatic dynamic shapes are disabled for this compile. "
                )
                + "`torch.compiler.config.dynamic_sources`/"
                "`torch.compiler.config.unbacked_sources` do not apply to "
                "Python floats. NaN/Infinity and cudagraphs still specialize."
                + _SCALAR_TENSOR_RECOMPILE_HINT
            ),
        )
        return ConstantVariable.create(value=value, source=builder.source)

    # NB: At the point we've gotten here, we don't assume static by
    # default.  Since we have a guard mechanism, there isn't really any
    # downside to trying to be dynamic for float all the time.  Unlike
    # ints, this won't make codegen perf worse.  Modest cost to compile
    # time.

    wrapped_value = torch.tensor(value, dtype=torch.float64)

    # We don't support symbolic floats for torch.func grad-tracking tensors
    # See https://github.com/pytorch/pytorch/pull/140828 for more
    # context.
    if torch._C._functorch.is_gradtrackingtensor(wrapped_value):
        builder.install_guards(
            GuardBuilder.CONSTANT_MATCH,
            recompile_hint=(
                f"Dynamo specialized the float `{strip_local_scope(builder.source.name)}` to "
                f"`{value!r}` because torch.func grad tracking tensorifies "
                "the value. There is no dynamic-shape setting for this path; "
                "keep the value stable or move the computation out of the "
                f"torch.func grad-tracking region.{_SCALAR_TENSOR_RECOMPILE_HINT}"
            ),
        )
        return ConstantVariable.create(value=value, source=builder.source)

    # TODO: Switch RandomValueSource over to use this, this is more
    # accurate
    if isinstance(builder.get_source(), RandomValueSource):
        raise AssertionError("RandomValueSource is not supported for symfloat wrapping")
    install_guard(
        builder.get_source().make_guard(GuardBuilder.TYPE_MATCH),
        recompile_hint=(
            f"Dynamo wrapped `{strip_local_scope(builder.source.name)}` as a symbolic float and "
            "guards that it remains a float. Changing only the value does "
            "not fail this guard; changing the Python type changes graph "
            "construction and forces a recompile. If tensor semantics are "
            "acceptable, pass a tensor instead."
        ),
    )

    # The FloatTensorSource here is just for pedantic correctness: if you
    # guard against an UnspecializedPythonVariable, you need to guard
    # against the tensor-ified version of the local, otherwise it's not a
    # Tensor.  However, we never let the UnspecializedPythonVariable escape
    # here, so there should never actually be any guards against this
    # source.
    source = FloatTensorSource(builder.get_source())
    options = {"source": source, "raw_value": value}

    # TODO: Maybe the tensor-ification should be built into the source,
    # rather than by special pattern match
    example_value = wrap_to_fake_tensor_and_record(
        wrapped_value, tx=builder.tx, is_tensor=False, source=source
    )
    proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(wrapped_value),
        example_value,
        source=source,
    )
    cache_real_value_when_export(builder.tx, proxy, wrapped_value)

    unspec_var = wrap_fx_proxy_cls(
        UnspecializedPythonVariable,
        tx=builder.tx,
        proxy=proxy,
        example_value=example_value,
        subclass_type=None,
        **options,
    )
    if not isinstance(unspec_var, UnspecializedPythonVariable):
        raise AssertionError(
            f"Expected UnspecializedPythonVariable, got {type(unspec_var)}"
        )
    builder.tx.output.unspec_variable_map[builder.name] = unspec_var

    if builder.tx.export and not isinstance(builder.get_source(), LocalSource):
        raise AssertionError(
            f"Dynamo attempts to add additional input during export: value={wrapped_value}, source={builder.get_source()}"
        )
    fake_tensor_value = None
    example_value = unspec_var.proxy.node.meta["example_value"]
    if not is_fake(example_value):
        raise AssertionError(
            f"Expected fake tensor example_value, got {type(example_value)}"
        )

    fake_tensor_value = example_value
    fake_mode = maybe_get_fake_mode(fake_tensor_value)
    if fake_mode is not builder.tx.fake_mode:
        raise AssertionError(
            f"fake mode ({fake_mode}) from fake tensor metadata doesn't match mode"
            f" ({builder.tx.fake_mode}) from InstructionTranslator"
        )

    # There's something a bit incoherent about pass_arg_as_tensor,
    # specifically regarding sources.
    #
    # Specifically, suppose we have "x: float" local argument.  We
    # eventually end up with an UnspecializedPythonVariable denoting
    # torch.as_tensor(x)... but it's source is still L['x'] (which if you
    # accessed it directly is a float!)  So you gotta be careful when
    # setting up your guards, because it's still going to be a float at
    # this point, the conversion happens only precisely at the point we're
    # actually calling the FX graph.  This happens to be what we want for
    # shape guard generation, but it's kind of unintuitive.
    proxy.node.meta["grapharg"] = GraphArg(
        builder.get_source(),
        wrapped_value,
        pass_arg_as_tensor=True,
        # type: ignore[arg-type]
        fake_tensor=fake_tensor_value,
        is_tensor=False,
        example_strong_ref=wrapped_value,
    )

    # Directly do item to bypass capture_scalar_outputs
    #
    # Must use root_tracer, not output.create_proxy (current tracer):
    # this VariableTracker (and the proxy it wraps) gets reused across
    # every later reference to the same source, via
    # output.variable_tracker_cache. If it's first built while tracing a
    # HOP body (e.g. torch.utils.checkpoint), a sibling HOP subgraph
    # reusing the same source later gets the cached proxy back verbatim
    # but can't reach it via its own tracer's parent chain.
    # See https://github.com/pytorch/pytorch/issues/193194.
    r = wrap_fx_proxy(
        builder.tx,
        builder.tx.output.root_tracer.create_proxy(
            "call_method",
            "item",
            *proxy_args_kwargs([unspec_var], {}),
        ),
    )
    # type: ignore[attr-defined]
    builder.tx.output.tracked_fakes.append(TrackedFake(r.sym_num, builder.source, None))

    get_metrics_context().set("tensorify_float_attempt", True, overwrite=True)

    return r


def wrap_unspecialized_primitive(
    builder: VariableBuilder, value: Any
) -> VariableTracker:
    if builder.name in builder.tx.output.unspec_variable_map:
        return builder.tx.output.unspec_variable_map[builder.name]

    # Match the runtime calling convention: codegen passes graph args with
    # pass_arg_as_tensor=True through torch._as_tensor_fullprec.
    wrapped_value = torch._as_tensor_fullprec(value)
    if not isinstance(builder.get_source(), RandomValueSource):
        install_guard(builder.get_source().make_guard(GuardBuilder.TYPE_MATCH))

    options = {"source": builder.get_source()}
    options.update({"raw_value": value})

    example_value = wrap_to_fake_tensor_and_record(
        wrapped_value, tx=builder.tx, is_tensor=False, source=builder.get_source()
    )
    proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(wrapped_value),
        example_value,
        source=builder.get_source(),
    )
    cache_real_value_when_export(builder.tx, proxy, wrapped_value)

    unspec_var = wrap_fx_proxy_cls(
        UnspecializedPythonVariable,
        tx=builder.tx,
        proxy=proxy,
        example_value=example_value,
        subclass_type=None,
        **options,
    )
    # type: ignore[assignment]
    builder.tx.output.unspec_variable_map[builder.name] = unspec_var
    if not is_constant_source(builder.get_source()):
        if builder.tx.export and not isinstance(builder.get_source(), LocalSource):
            raise AssertionError(
                f"Dynamo attempts to add additional input during export: value={wrapped_value}, source={builder.get_source()}"
            )
        fake_tensor_value = None
        if unspec_var.is_python_constant():
            # TODO: when can this happen?
            example_value = unspec_var.as_python_constant()
        else:
            # type: ignore[attr-defined]
            example_value = unspec_var.proxy.node.meta["example_value"]
        if not is_fake(example_value):
            raise AssertionError(
                f"Expected fake tensor example_value, got {type(example_value)}"
            )

        fake_tensor_value = example_value
        fake_mode = maybe_get_fake_mode(fake_tensor_value)
        if fake_mode is not builder.tx.fake_mode:
            raise AssertionError(
                f"fake mode ({fake_mode}) from fake tensor metadata doesn't match mode"
                f" ({builder.tx.fake_mode}) from InstructionTranslator"
            )

        proxy.node.meta["grapharg"] = GraphArg(
            builder.get_source(),
            wrapped_value,
            pass_arg_as_tensor=True,
            # type: ignore[arg-type]
            fake_tensor=fake_tensor_value,
            is_tensor=False,
            example_strong_ref=wrapped_value,
        )
    return unspec_var


def wrap_dynamic_scalar(
    builder: VariableBuilder, value: _DynamicScalar
) -> VariableTracker:
    is_int = isinstance(value, DynamicInt)
    source = DynamicScalarSource(builder.source, is_int)
    if id(value) in builder.tx.output.root_tracer.dynamic_scalar_nodes:
        # If we've already seen this dynamic scalar, reuse the existing
        # SymInt/SymFloat node.
        node = builder.tx.output.root_tracer.dynamic_scalar_nodes[id(value)]
    else:
        sym = builder.tx.output.shape_env.create_unspecified_symbol(
            value.real,  # type: ignore[attr-defined]
            source=source,
            dynamic_dim=DimDynamic.DYNAMIC,
        )
        node = builder.tx.output.shape_env.create_symintnode(
            sym,
            hint=value.real,  # type: ignore[attr-defined]
            source=source,
        )
        if not isinstance(node, SymInt):
            raise AssertionError(f"Expected SymInt, got {type(node)}")

    # Bind to graph input
    sym_node_proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(node),
        node,
        source=source,
    )
    sym_node_proxy.node.meta["grapharg"] = GraphArg(
        source,
        node,
        False,
        None,
        is_tensor=False,
        example_strong_ref=node,
    )
    sym_expr = node.node.expr
    if not isinstance(sym_expr, sympy.Symbol):
        raise AssertionError(f"{sym_expr} is not a basic Symbol.")
    builder.tx.output.tracked_fakes.append(TrackedFake(node, source, None))
    return SymNodeVariable.create(builder.tx, sym_node_proxy, node)


def wrap_sym_input(
    builder: VariableBuilder, value: torch.SymBool | torch.SymInt
) -> VariableTracker:
    # Note: this doesn't handle nested symints.
    # For SymBool input, we reuse the infra for SymInt by simulating SymBool with a SymInt in dynamo.

    # Concretely,
    # 1. We create a SymInt in dynamo's shape_env, whose source is constructed as ConvertIntSource(builder.source).
    # so that guards on the SymInts can be effectively applied on the original SymBool in user program.
    # 2. We create a SymBool based on the SymInt in dynamo's ShapeEnv. Because the original user program
    # depends on the value being a SymBool. This allows dynamo to interpret the user's program correctly.
    source = (
        builder.source
        if isinstance(value, torch.SymInt)
        else ConvertIntSource(builder.source)
    )
    new_symint = None
    if value.node.has_hint():
        new_symint = builder.tx.output.shape_env.create_unspecified_symint_and_symbol(
            int(value.node.hint),  # type: ignore[bad-argument-type]
            source,
            dynamic_dim=DimDynamic.DYNAMIC,
        )
    else:
        if isinstance(value, torch.SymBool):
            # We need to create an unbacked symint to replace the unbacked symbool.
            new_symint = builder.tx.output.shape_env.create_unbacked_symint()
        else:
            shape_env = builder.tx.output.shape_env
            if not torch.compiler._is_non_strict_tracing():
                # TODO: Need to enable this for Dynamo after broader
                # verification. See
                # test_raw_unbacked_symint_input_graph_breaks_outside_non_strict.
                unimplemented(
                    gb_type="Attempted to wrap unbacked SymInt",
                    context="",
                    explanation="Unbacked SymInt input is not supported yet.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            if value.node.shape_env is shape_env:
                # SymInt already belongs to this ShapeEnv; no
                # transfer needed, reuse it directly.
                new_symint = value
            else:
                new_expr = shape_env._transfer_foreign_expr_as_unbacked(
                    value, source=source
                )
                new_symint = shape_env.create_symintnode(
                    new_expr, hint=None, source=source
                )
    if new_symint is None:
        raise AssertionError("new_symint must not be None after wrapping")
    if not isinstance(new_symint, SymInt):
        raise AssertionError(f"Expected SymInt, got {type(new_symint)}")
    sym_node_proxy = builder.tx.output.root_tracer.create_graph_input(
        re.sub(r"[^a-zA-Z0-9]+", "_", builder.name),
        type(new_symint),
        new_symint,
        source=source,
    )

    sym_node_proxy.node.meta["grapharg"] = GraphArg(
        source,
        new_symint,
        False,
        None,
        is_tensor=False,
        example_strong_ref=new_symint,
    )
    sym_expr = new_symint.node.expr
    if isinstance(sym_expr, sympy.Symbol):
        builder.tx.output.tracked_fakes.append(TrackedFake(new_symint, source, None))

    tracing_symint = (
        new_symint if isinstance(value, torch.SymInt) else new_symint == 1
    )  # cast it back to symbool for tracing
    return SymNodeVariable(sym_node_proxy, tracing_symint)


def wrap_int_wrapper(builder: VariableBuilder, value: Any) -> VariableTracker:
    from torch.export.dynamic_shapes import _DimHintType

    if value.dynamism is None or value.dynamism.type == _DimHintType.STATIC:
        return builder.wrap_symint(value.val)
    elif value.dynamism.type == _DimHintType.DYNAMIC:
        log.debug(
            "%s marked %s via IntWrapper",
            builder.source.name,
            DimDynamic.DYNAMIC,
        )
        return builder.wrap_symint(
            value.val,
            dynamism=DimDynamic.DYNAMIC,
            context=SymIntSymbolicContext(
                constraint=RelaxedUnspecConstraint(warn_only=False)
            ),
        )
    elif value.dynamism.type == _DimHintType.AUTO:
        log.debug(
            "%s marked %s via IntWrapper",
            builder.source.name,
            DimDynamic.DYNAMIC,
        )
        return builder.wrap_symint(value.val, dynamism=DimDynamic.DYNAMIC)
    else:
        raise RuntimeError(f"Undefined dynamism {value.dynamism}")
