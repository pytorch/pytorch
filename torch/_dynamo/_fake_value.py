"""
Running an FX node of the graph that Dynamo builds: get_fake_value runs it on fake
tensors to get its example value, get_real_value on real tensors, and run_node does
the call for both. torch._dynamo.utils imports these names back.
"""

from __future__ import annotations

import copy
import functools
import inspect
import threading
from contextlib import contextmanager
from typing import Any, NoReturn, TYPE_CHECKING

import torch
import torch.utils._pytree as pytree
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses import UnsupportedFakeTensorException
from torch._subclasses.fake_tensor import is_fake
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .graph_utils import _get_flat_args
from .utils import (
    bytecode_tracing_timed,
    deepcopy_to_fake_tensor,
    is_lazy_module,
    log,
    wrap_fake_exception,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._subclasses.fake_tensor import CppFakeTensorMode, FakeTensorMode


def extract_fake_example_value(node: torch.fx.Node, required: bool = True) -> Any:
    if "example_value" in node.meta and is_fake(node.meta["example_value"]):
        return node.meta["example_value"]
    elif required:
        from torch._dynamo.exc import unimplemented

        from . import graph_break_hints

        unimplemented(
            gb_type="Missing FakeTensor example value",
            context=str(node),
            explanation=f"`FakeTensor` example value was required for {node} but not available.",
            hints=[*graph_break_hints.DYNAMO_BUG],
        )
    else:
        return None


def ensure_graph_fake(e: Any, tx: InstructionTranslatorBase) -> Any:
    from torch._subclasses.fake_tensor import maybe_get_fake_mode

    if maybe_get_fake_mode(e) is not tx.fake_mode:
        raise AssertionError(
            f"Expected fake mode of e to be tx.fake_mode, got {maybe_get_fake_mode(e)} vs {tx.fake_mode}"
        )
    return e


def get_fake_values_from_nodes(
    tx: InstructionTranslatorBase, nodes: Any, allow_non_graph_fake: bool
) -> Any:
    def visit(n: torch.fx.Node) -> Any:
        if n.op == "call_function" and "example_value" not in n.meta:
            # fake tensor validity is checked inside get_fake_value using
            # ensure_graph_fake
            return get_fake_value(n, tx, allow_non_graph_fake)

        elif n.op == "get_attr" and "example_value" not in n.meta:
            if n.target not in tx.output.nn_modules:
                raise AssertionError(
                    f"Expected n.target {n.target!r} to be in tx.output.nn_modules"
                )
            gm = tx.output.nn_modules[n.target]  # type: ignore[index]
            if not isinstance(gm, torch.fx.GraphModule):
                raise AssertionError(
                    f"Expected gm to be a torch.fx.GraphModule, got {type(gm)}"
                )
            return gm

        out = n.meta["example_value"]
        if not allow_non_graph_fake and isinstance(out, torch.Tensor):
            return ensure_graph_fake(out, tx)
        return out

    return torch.fx.node.map_arg(nodes, visit)


def get_concrete_sizes_from_symints(
    msg: str, fake_mode: FakeTensorMode | CppFakeTensorMode | None
) -> str:
    """
    Replace symbolic size expressions (like 's0', 's94') in error messages
    with their concrete runtime values for better readability.

    Example: "size (s94)" -> "size (s94: hint= 10)" if s94's value is 10.
    """
    import re

    from sympy.core.numbers import Integer

    if fake_mode is None:
        return msg

    pattern = r"\(s(\d+)\)"
    if fake_mode.shape_env is None:
        raise AssertionError("fake_mode.shape_env must not be None")
    shape_env = fake_mode.shape_env
    backed_var_to_val = shape_env.backed_var_to_val

    def replace_sym(match: Any) -> str:
        sym_name = f"s{match.group(1)}"
        val = next(
            (v for k, v in backed_var_to_val.items() if k.name == sym_name),
            None,
        )
        if isinstance(val, (int, Integer)):
            return f"({sym_name}: hint = {str(val)})"
        return match.group(0)

    msg = re.sub(pattern, replace_sym, msg)
    return msg


def _wrap_graph_break_with_torch_runtime_err(gb_fn: Callable[[], NoReturn]) -> NoReturn:
    from .exc import TorchRuntimeError, Unsupported

    try:
        gb_fn()
    except Unsupported as e:
        exc = TorchRuntimeError(str(e), getattr(e, "real_stack", None))
        raise exc.with_traceback(e.__traceback__) from None
    raise AssertionError("should be unreachable")


def _custom_op_fake_impl_pending(tx: InstructionTranslatorBase, target: Any) -> bool:
    """True if ``target`` is a custom op whose ``register_fake`` ran earlier in
    this trace -- i.e. its ``_abstract_fn`` has a pending (not-yet-applied)
    attribute mutation. Distinguishes an op defined+register_fake'd inside the
    compiled function (recoverable via graph break) from a genuinely
    unregistered op (should hard-error with actionable guidance).

    Only detects the ``CustomOpDef.register_fake`` method form (a tracked
    pending ``_abstract_fn`` store on ``tx.output.side_effects``); other forms
    (e.g. an op with no ``CustomOpDef``, or a definition inside a HOP body whose
    mutation lives in a subtracer) fall through to the hard error, preserving
    pre-existing behavior."""
    if not isinstance(target, torch._ops.OpOverload):
        return False
    from torch._library.custom_ops import _maybe_get_opdef

    opdef = _maybe_get_opdef(target)
    if opdef is None:
        return False
    side_effects = tx.output.side_effects
    vt = side_effects.id_to_variable.get(id(opdef))
    if vt is None:
        return False
    return side_effects.has_pending_mutation_of_attr(vt, "_abstract_fn")


def _tensor_device_types(tree: Any) -> frozenset[str]:
    return frozenset(
        t.device.type for t in pytree.tree_leaves(tree) if isinstance(t, torch.Tensor)
    ) - {"meta"}


def _records_graph_break_ops(tx: InstructionTranslatorBase) -> bool:
    package = tx.output.package
    return package is not None and package.records_graph_break_ops


def _record_graph_break_op(
    tx: InstructionTranslatorBase, record: Callable[[Any], object]
) -> None:
    """Calls ``record`` with the capture package, if it records graph-break ops. A
    failure only drops the record, so the graph break or error being handled stands."""
    if not _records_graph_break_ops(tx):
        return
    try:
        record(tx.output.package)
    except Exception:
        log.debug("precompile: dropped a graph-break op record", exc_info=True)


def _is_subclass_data_ptr_error_in_custom_op(
    node: torch.fx.Node, cause: BaseException, args: Any, kwargs: Any
) -> bool:
    from torch._library.utils import parse_namespace
    from torch._subclasses.fake_impls import _is_builtin_namespaces

    target = node.target
    if isinstance(target, torch._ops.OpOverloadPacket):
        namespace = parse_namespace(target._qualified_op_name)[0]
    elif isinstance(target, torch._ops.OpOverload):
        namespace = target.namespace
    else:
        return False
    return (
        node.op == "call_function"
        and namespace not in _is_builtin_namespaces
        # Message from throwNullDataPtrError in c10/core/StorageImpl.cpp. The
        # "(e.g." suffix excludes the "doesn't have storage" variant.
        and str(cause).startswith("Cannot access data pointer of Tensor (e.g.")
        and any(
            is_traceable_wrapper_subclass(t) for t in pytree.tree_leaves((args, kwargs))
        )
    )


def _record_fake_op_graph_break(
    tx: InstructionTranslatorBase,
    node: torch.fx.Node,
    args: Any,
    kwargs: Any,
    failed_op: object = None,
) -> None:
    # The op graph-breaks, then runs eagerly on its inputs' devices.
    _record_graph_break_op(
        tx,
        lambda p: p.add_graph_break_op(
            node.target, failed_op, _tensor_device_types((args, kwargs))
        ),
    )


def _fake_nn_module_args(
    node: torch.fx.Node,
    tx: InstructionTranslatorBase,
    args: Any,
    fake_mode: FakeTensorMode | CppFakeTensorMode,
) -> tuple[Any, Any]:
    """The args of a call_method node and the module of a call_module node, copied to fake_mode."""
    op = node.op
    nnmodule = None
    if op == "call_method" and len(args) > 0 and isinstance(args[0], torch.nn.Module):
        # If the first argument is nn.Module, should copy to fake mode.
        args = (deepcopy_to_fake_tensor(args[0], fake_mode),) + tuple(args[1:])

    if op == "call_module":
        nnmodule = tx.output.nn_modules[node.target]  # type: ignore[index]

        if (
            is_lazy_module(nnmodule)
            and inspect.getattr_static(nnmodule, "_initialize_hook", None) is not None
        ):
            # In the case of a lazy module, we want to run
            # the pre-hooks which initialize it.
            # Afterwards, lazy module deletes its pre-hooks
            # to avoid treating it as lazy on subsequent recompile.
            nnmodule._infer_parameters(nnmodule, args)

        # no matter it's lazy module or not, we should copy to fake mode.
        nnmodule = deepcopy_to_fake_tensor(nnmodule, fake_mode)

    return args, nnmodule


def _raise_for_fake_runtime_error(
    e: RuntimeError,
    node: torch.fx.Node,
    tx: InstructionTranslatorBase,
    args: Any,
    kwargs: Any,
    fake_mode: FakeTensorMode | CppFakeTensorMode,
) -> NoReturn:
    """Turns a RuntimeError of running node on fake tensors into a graph break or a user error."""
    from torch.utils._sympy.value_ranges import ValueRangeError

    from . import graph_break_hints
    from .exc import unimplemented, UserError, UserErrorType

    op = node.op
    cause: BaseException = e
    if e.__cause__ is not None:
        cause = e.__cause__

    graph_break_causes = (
        torch._subclasses.fake_tensor.DataDependentOutputException,
        torch._subclasses.fake_tensor.DynamicOutputShapeException,
        torch._subclasses.fake_tensor.UnsupportedOperatorException,
    )
    if isinstance(cause, graph_break_causes):
        # These graph-break below; so do the TypeError and pending fake impl
        # branches.
        _record_fake_op_graph_break(tx, node, args, kwargs, cause.func)
    if isinstance(cause, torch._subclasses.fake_tensor.DataDependentOutputException):
        # capture_scalar_outputs only works for these ops right now
        # see torch/_subclasses/fake_impls.py
        if cause.func in (
            torch.ops.aten.item.default,
            torch.ops.aten._local_scalar_dense.default,
        ):
            # does this actually get triggered?
            hints = [
                "Enable tracing of data-dependent output operators with "
                "`torch._dynamo.config.capture_scalar_outputs = True`",
            ]
        else:
            hints = [
                "Consider wrapping the operator into a PyTorch-understood custom operator "
                "(see https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html)",
            ]
        unimplemented(
            gb_type="Data dependent operator",
            context=str(cause.func),
            explanation=f"Operator `{cause.func}` has a non-Tensor output "
            "whose value is dependent on the data of Tensor inputs.",
            hints=hints,
            from_exc=cause,
        )
    elif isinstance(cause, torch._subclasses.fake_tensor.DynamicOutputShapeException):
        if not torch._dynamo.config.capture_dynamic_output_shape_ops:
            unimplemented(
                gb_type="Dynamic shape operator",
                context=str(cause.func),
                explanation=f"Operator `{cause.func}`'s output shape depends on input Tensor data.",
                hints=[
                    "Enable tracing of dynamic shape operators with "
                    "`torch._dynamo.config.capture_dynamic_output_shape_ops = True`",
                ],
                from_exc=cause,
            )
        else:
            unimplemented(
                gb_type="Dynamic shape operator (no meta kernel)",
                context=str(cause.func),
                explanation=f"Operator `{cause.func}` does not have a meta kernel that supports dynamic output shapes",
                hints=[
                    "Please report an issue to PyTorch",
                ],
                from_exc=cause,
            )
    elif isinstance(cause, torch._subclasses.fake_tensor.UnsupportedOperatorException):
        op = cause.func  # type: ignore[assignment]
        import_suggestion = ""
        if isinstance(op, torch._ops.OpOverload):
            maybe_pystub = torch._C._dispatch_pystub(
                op._schema.name, op._schema.overload_name
            )
            if maybe_pystub is not None:
                module, ctx = maybe_pystub
                import_suggestion = (
                    f"It's possible that the support was implemented in "
                    f"module `{module}` and you may need to `import {module}`"
                    f"({ctx}), otherwise "
                )
        unimplemented(
            gb_type="Operator does not support running with fake tensors",
            context=f"unsupported operator: {cause.func}",
            explanation="",
            hints=[
                f"{import_suggestion}see "
                "https://docs.google.com/document/d/1GgvOe7C8_NVOMLOCwDaYV1mXXyHMXY7ExoewHqooxrs/edit#heading=h.64r4npvq0w0"
                " for how to fix",
            ],
            from_exc=cause,
        )
    elif isinstance(
        cause, torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode
    ):
        raise UserError(
            UserErrorType.CONSTRAINT_VIOLATION,
            str(cause),
            case_name="constrain_as_size_example",
        ) from cause
    elif isinstance(cause, torch._subclasses.fake_tensor.FakeTensorDeviceMismatchError):
        _wrap_graph_break_with_torch_runtime_err(
            lambda: unimplemented(
                gb_type="Tensor device mismatch",
                context=f"{op} {node.target}",
                explanation=str(cause),
                hints=["Move inputs, parameters, and buffers to the same device."],
                from_exc=cause,
            )
        )
        raise AssertionError("should not be reachable") from None
    elif isinstance(cause, ValueRangeError):
        raise UserError(UserErrorType.CONSTRAINT_VIOLATION, e.args[0]) from e
    elif isinstance(cause, TypeError) and "argument" in str(cause):
        _record_fake_op_graph_break(tx, node, args, kwargs)
        unimplemented(
            gb_type="TypeError when making fake tensor call",
            context=f"TypeError {node.target}: {cause}",
            explanation="",
            hints=[*graph_break_hints.USER_ERROR],
            from_exc=cause,
        )
    elif "no fake impl registered" in str(cause) and _custom_op_fake_impl_pending(
        tx, node.target
    ):
        # A custom op was defined and register_fake'd inside the compiled
        # function, then called. Under nested graph breaks Dynamo traces
        # into the inlined op definition, so register_fake's mutation of
        # _abstract_fn is recorded as a pending side effect rather than run
        # eagerly; it is not yet applied to the real op when the op is called
        # here, so its fake kernel raises "no fake impl registered". (Without
        # nested graph breaks the definition graph-breaks and the op is fully
        # registered before the call, so this path is not hit.) Graph break:
        # the definition (and register_fake) run eagerly and the op call
        # itself falls back to eager -- it is not captured into the resumed
        # graph. Unlike the generic RuntimeError below this is recoverable,
        # so do NOT wrap it as a hard TorchRuntimeError.
        # NB: gated on a pending _abstract_fn mutation so a genuinely
        # unregistered op still hard-errors below with actionable guidance.
        _record_fake_op_graph_break(tx, node, args, kwargs)
        unimplemented(
            gb_type="Custom op missing fake impl during tracing",
            context=f"{node.target}",
            explanation="A custom operator was defined and register_fake'd "
            "inside the compiled function, then called before the "
            "register_fake side effect was applied.",
            hints=[*graph_break_hints.SUPPORTABLE],
            from_exc=cause,
        )
    elif _is_subclass_data_ptr_error_in_custom_op(node, cause, args, kwargs):
        # Stay a hard error: the data pointer may have been read by the
        # op's own fake impl, which an eager fallback would hide.
        _wrap_graph_break_with_torch_runtime_err(
            lambda: unimplemented(
                gb_type="Custom op accessed a data pointer with a Tensor subclass input",
                context=f"{node.target}",
                explanation="A custom op accessed a data pointer while one of its inputs is a Tensor subclass wrapping FakeTensors. "
                "Either the subclass's `__torch_dispatch__` passed the op through, so the op's own implementation ran on fake data "
                "instead of its registered fake implementation, or the fake implementation itself accessed a data pointer. "
                "Tensor subclasses are desugared into plain tensors only in the compiled graph, not while Dynamo traces the op.",
                hints=[
                    "Register a rule for this op and subclass with `torch.library.register_torch_dispatch` that unwraps the subclass, so the fake implementation runs. The rule also runs in eager mode. Rewrap outputs if needed.",
                    "Alternatively, make the subclass's `__torch_dispatch__` unwrap its inputs for this op.",
                    "If the fake implementation accesses a data pointer, remove that access: fake implementations must not read data.",
                ],
                from_exc=cause,
            )
        )
        raise AssertionError("should not be reachable") from None
    msg = get_concrete_sizes_from_symints(str(e), fake_mode)
    from .exc import (
        FakeTensorObservedException,
        ObservedException,
        raise_observed_exception,
    )

    if not node.users:
        tx.output.graph.erase_node(node)
    try:
        raise_observed_exception(RuntimeError, tx, args=[msg])
    except ObservedException as e:
        raise FakeTensorObservedException(msg, real_stack=e.real_stack) from None


@bytecode_tracing_timed("get_fake_value")
def get_fake_value(
    node: torch.fx.Node,
    tx: InstructionTranslatorBase,
    allow_non_graph_fake: bool = False,
) -> Any:
    """
    Run the computation represented by `node` using fake tensors and return the result.

    allow_non_graph_fake: whether to allow the return result to be:
        1. non-fake or 2. fake that is not created by this instance of Dynamo.
        If `True`, you must be prepared to deal with such return values, ideally
        by further wrapping them as this graph's fakes.
    """
    from .exc import Unsupported

    # FX Node should always return the same fake value
    if "example_value" in node.meta and is_fake(node.meta["example_value"]):
        return node.meta["example_value"]

    args, kwargs = get_fake_values_from_nodes(
        tx, (node.args, node.kwargs), allow_non_graph_fake
    )

    if tx.output.track_nodes_for_deduplication:
        flat_args_kwargs = get_fake_values_from_nodes(
            tx, _get_flat_args(node, {}), allow_non_graph_fake
        )
        id_to_initial_version = {
            id(arg): arg._version for arg in flat_args_kwargs if is_fake(arg)
        }
    else:
        # pyrefly: ignore [implicit-any]
        flat_args_kwargs = []
        # pyrefly: ignore [implicit-any]
        id_to_initial_version = {}

    fake_mode = tx.fake_mode
    if fake_mode is None:
        raise AssertionError("fake_mode must not be None")
    args, nnmodule = _fake_nn_module_args(node, tx, args, fake_mode)

    if node.name in ["interpolate", "is_integer", "wrapped_gradient"] or any(
        isinstance(a, complex) for a in args
    ):
        # We need to specialize symfloats for now. Eventually we should do a tensorify pass in dynamo.
        args = tuple(
            (
                float(arg)
                if isinstance(arg, torch.SymFloat) and arg.node.hint is not None
                else arg
            )
            for arg in args
        )

    try:
        from torch._dynamo.eval_frame import _use_eager_on_nested_compile

        with fake_mode, enable_python_dispatcher(), _use_eager_on_nested_compile():
            ret_val = wrap_fake_exception(
                lambda: run_node(tx.output, node, args, kwargs, nnmodule)
            )
    except Unsupported as e:
        # run_node and wrap_fake_exception graph-break on these.
        fake_failures = (NotImplementedError, UnsupportedFakeTensorException)
        if isinstance(e.__cause__, fake_failures):
            _record_fake_op_graph_break(tx, node, args, kwargs)
        raise
    except RuntimeError as e:
        _raise_for_fake_runtime_error(e, node, tx, args, kwargs, fake_mode)

    if not allow_non_graph_fake:
        _ = pytree.tree_map_only(
            torch.Tensor,
            functools.partial(ensure_graph_fake, tx=tx),
            ret_val,  # type: ignore[unbound-name]
        )

    if tx.output.track_nodes_for_deduplication:
        tx.output.region_tracker.track_node_mutations(
            node,
            flat_args_kwargs,
            id_to_initial_version,
        )

    return ret_val


_current_node = threading.local()


def get_current_node() -> torch.fx.Node | None:
    return getattr(_current_node, "value", None)


@contextmanager
def set_current_node(node: torch.fx.Node) -> Generator[None, None, None]:
    old = get_current_node()
    _current_node.value = node
    try:
        yield
    finally:
        _current_node.value = old


def run_node(
    tracer: Any, node: torch.fx.Node, args: Any, kwargs: Any, nnmodule: Any
) -> Any:
    """
    Runs a given node, with the given args and kwargs.

    Behavior is dictated by a node's op.

    run_node is useful for extracting real values out of nodes.
    See get_real_value for more info on common usage.

    Note: The tracer arg is only used for 'get_attr' ops
    Note: The nnmodule arg is only used for 'call_module' ops

    Nodes that are not call_function, call_method, call_module, or get_attr will
    raise an AssertionError.
    """
    op = node.op

    with set_current_node(node):

        def make_error_message(e: object) -> str:
            return (
                f"Dynamo failed to run FX node with fake tensors: {op} {node.target}(*{args}, **{kwargs}): got "
                + repr(e)
            )

        from .exc import Unsupported

        try:
            if op == "call_function":
                return node.target(*args, **kwargs)  # type: ignore[operator]
            elif op == "call_method":
                if not hasattr(args[0], node.target):  # type: ignore[arg-type]
                    from . import graph_break_hints
                    from .exc import unimplemented

                    unimplemented(
                        gb_type="Missing attribute when running call_method node",
                        context="",
                        explanation=make_error_message("attribute not defined"),
                        hints=[*graph_break_hints.USER_ERROR],
                    )
                return getattr(args[0], node.target)(*args[1:], **kwargs)  # type: ignore[arg-type]
            elif op == "call_module":
                if nnmodule is None:
                    raise AssertionError("nnmodule must not be None for call_module op")
                return nnmodule(*args, **kwargs)
            elif op == "get_attr":
                return tracer.output_graph.get_submodule(node.target)
            elif op == "placeholder":
                if "example_value" not in node.meta:
                    raise AssertionError(
                        "Expected 'example_value' in node.meta for placeholder op"
                    )
                return node.meta["example_value"]

        except (NotImplementedError, UnsupportedFakeTensorException) as e:
            # NB: mimic how wrap_fake_exception does it
            from . import graph_break_hints
            from .exc import unimplemented

            hints = [*graph_break_hints.USER_ERROR]
            if isinstance(e, NotImplementedError):
                hints += [
                    "If the op is a custom op, did you implement a fake tensor implementation? "
                    "(e.g. with `@my_custom_op.register_fake`)",
                    "If the op is a PyTorch op, please file an issue to PyTorch.",
                ]

            unimplemented(
                gb_type="NotImplementedError/UnsupportedFakeTensorException when running FX node",
                context="",
                explanation=make_error_message(e),
                hints=hints,
                from_exc=e,
            )
        except Unsupported:
            raise
        except IndexError:
            # Re-raise IndexError from tensor dim validation (e.g. canonicalize_dim,
            # maybe_wrap_dim) so it reaches the user as IndexError, not RuntimeError.
            # This is intentionally broad: an internal Dynamo indexing bug would also
            # propagate this way, but such bugs are rare and the traceback is preserved.
            raise
        except Exception as e:
            raise RuntimeError(make_error_message(e)).with_traceback(
                e.__traceback__
            ) from e

    raise AssertionError(op)


def get_real_value(node: torch.fx.Node, tracer: Any) -> Any:
    """
    Run the actual computation represented by `node` and return the result.
    This will execute any dependent nodes in the graph as well.
    """
    from . import graph_break_hints
    from .exc import unimplemented

    cache = tracer.real_value_cache
    if node in cache:
        return cache[node]

    op = node.op
    args, kwargs = torch.fx.node.map_arg(  # type: ignore[misc]
        (node.args, node.kwargs),
        lambda n: get_real_value(n, tracer),
    )

    if op == "placeholder" and "grapharg" in node.meta:
        return node.meta["grapharg"].example

    if op == "call_module":
        nn_module = tracer.output_graph.nn_modules[node.target]
        if not is_lazy_module(nn_module):
            nn_module = copy.deepcopy(nn_module)
        else:
            # In the case of a lazy module, we want to run
            # the pre-hooks which initialize it
            nn_module(*args, **kwargs)
    else:
        nn_module = None

    try:
        real_value = run_node(tracer, node, args, kwargs, nn_module)
        cache[node] = real_value
    except RuntimeError as e:
        exn = e  # to make typing happy for the lambda
        _wrap_graph_break_with_torch_runtime_err(
            lambda: unimplemented(
                gb_type="RuntimeError when trying to get real value from fx.Node",
                context="",
                explanation="",
                hints=[*graph_break_hints.USER_ERROR],
                from_exc=exn,
            )
        )
        raise AssertionError("should not be reachable") from None
    return real_value
