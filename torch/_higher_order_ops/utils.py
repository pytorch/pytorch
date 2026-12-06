# mypy: allow-untyped-defs
import contextlib
import functools
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any, overload, TypeVar
from typing_extensions import ParamSpec

import torch
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch._dispatch.python import suspend_functionalization
from torch._functorch.vmap import restore_vmap
from torch._guards import detect_fake_mode
from torch._higher_order_ops.schema import HopSchema
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import is_custom_class
from torch._library.utils import zip_schema
from torch._ops import HigherOrderOperator, OperatorBase, OpOverload
from torch._subclasses.fake_tensor import (
    _validate_and_convert_non_fake_tensors,
    CppFakeTensorMode,
    FakeTensor,
    FakeTensorMode,
    is_fake_tensor,
    maybe_get_fake_mode,
    unset_fake_temporarily,
)
from torch._subclasses.functional_tensor import (
    disable_functional_mode,
    FunctionalTensor,
)
from torch.fx.experimental.proxy_tensor import (
    _temp_remove_metadata_torch_function_mode,
    disable_proxy_modes_tracing,
    make_fx,
)
from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts
from torch.fx.passes.shape_prop import _extract_tensor_metadata, TensorMetadata
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import is_traceable_wrapper_subclass


@dataclass
class UnsupportedAliasMutationException(RuntimeError):
    reason: str


def _fake_mode_handler(handler):
    """Adapt a HOP mode handler to DispatchKey.Fake.

    Pass the active mode or the first input's mode with the fake mode slot
    unset. Input modes are not entered; the handler controls mode entry.
    Restore an active mode when the handler returns or raises.
    """

    @torch._disable_dynamo
    @functools.wraps(handler)
    def impl(*args, **kwargs):
        with unset_fake_temporarily() as mode:
            if mode is None:
                for arg in pytree.arg_tree_leaves(*args, **kwargs):
                    mode = maybe_get_fake_mode(arg)
                    if mode is not None:
                        break
            if mode is None:
                raise AssertionError("No fake mode found for higher-order operator")
            return handler(mode, *args, **kwargs)

    return impl


def _find_or_create_fake_mode() -> FakeTensorMode | CppFakeTensorMode:
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    fake_mode = detect_fake_mode()
    if fake_mode is None:
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())

    return fake_mode


def autograd_not_implemented_inner(
    operator: OperatorBase, delayed_error: bool, *args: Any, **kwargs: Any
) -> Any:
    """If autograd is enabled and any of the arguments require grad this will either
    raise an error or return a DelayedError depending on the value of delayed.

    Args:
        operator: The Operator to call with the *args and **kwargs with
        op_name: The name of the Operator
        delayed_error: If True, return a DelayedError instead of raising an error
        args: The flattened operands to the Operator
        kwargs: The keyword arguments to the Operator

    Raises:
        RuntimeError: If autograd is enabled and any of the arguments to the Operator
    """
    with torch._C._AutoDispatchBelowAutograd():
        result = operator(*args, **kwargs)
        flat_operands = pytree.arg_tree_leaves(*args)
        if torch.is_grad_enabled() and any(
            f.requires_grad for f in flat_operands if isinstance(f, torch.Tensor)
        ):
            if delayed_error:
                err_fn = torch._C._functions.DelayedError(
                    f"Autograd not implemented for {str(operator)}",
                    1,
                )

                def fake_requires_grad(tensor):
                    if torch.is_floating_point(tensor) or torch.is_complex(tensor):
                        tensor = tensor.detach()
                        tensor.requires_grad = True
                    return tensor

                return pytree.tree_map_only(
                    torch.Tensor, lambda x: err_fn(fake_requires_grad(x)), result
                )
            else:
                raise RuntimeError(f"Autograd not implemented for {str(operator)}")
        return result


def autograd_not_implemented(op: OperatorBase, deferred_error: bool) -> Callable:
    def inner(*args, **kwargs):
        return autograd_not_implemented_inner(op, deferred_error, *args, **kwargs)

    return inner


def _maybe_run_with_interpreter(fn):
    maybe_interpreted_fn = fn
    if isinstance(fn, torch.fx.GraphModule) and fx_traceback.has_preserved_node_meta():
        # Running graph with interpreter is needed for propagating the stack_trace
        def graph_with_interpreter(*args):
            with fx_traceback.preserve_node_meta():
                return torch.fx.Interpreter(fn).run(*args)

        maybe_interpreted_fn = graph_with_interpreter
    return maybe_interpreted_fn


def _move_batch_dims_to_last_for_scan(unbatched_args, in_dims):
    # Parks the batch dim on the last axis so it never collides with the scan
    # dim (0). The -1 convention here is a scan/associative_scan contract, not a
    # general vmap one: both scan batch rules rely on the scan dim being 0.
    return pytree.tree_map(
        lambda x, bdim: x.movedim(bdim, -1) if bdim is not None else x,
        unbatched_args,
        in_dims,
    )


def _batch_dims_as_last_for_scan(in_dims):
    # Flat markers matching _move_batch_dims_to_last_for_scan: -1 where batched, else None.
    # Encodes the same scan-specific last-axis convention described there.
    return tuple(
        -1 if bdim is not None else None for bdim in pytree.tree_leaves(in_dims)
    )


class _VmapCombineFnWrapper:
    """Re-vmaps a scan/associative_scan combine_fn for use inside a scan batch rule.

    The wrapper re-applies vmap to ``combine_fn`` with the batch dim parked on the
    last axis (the scan-specific convention, see ``_move_batch_dims_to_last_for_scan``) so it
    cannot collide with the scan dim (0). It is constructed with a fixed ``in_dims``
    and passed as the combine_fn to the underlying HOP.

    Contract for callers:
      - ``in_dims`` are the flat, last-axis batch-dim markers for the combine_fn's
        positional arguments, and are held fixed for the wrapper's lifetime.
      - ``out_dims`` is ``None`` until ``__call__`` runs at least once, and only then
        holds the flat per-output markers aligned to the op's flat outputs. Because a
        scan HOP may not invoke the combine_fn at all (e.g. scan length < 2), a caller
        MUST check for ``out_dims is None`` and decide the fallback itself:
        ``associative_scan_batch_rule`` falls back to the xs batch dims (the op is a
        no-op so outputs alias xs), while ``scan_batch_rule`` asserts the op always
        runs. The consistency check below guards ``out_dims`` stability across steps,
        not ``in_dims`` correctness.
      - ``expected_out_dims`` (optional): the batch-dim markers the caller assumes the
        combine_fn outputs will carry. ``generic_associative_scan`` feeds combine_fn
        outputs back as the left-hand arguments on later recursion levels, reusing the
        fixed ``in_dims``; that is only valid if the outputs keep the same batchedness
        as those inputs. When the outputs diverge (e.g. batched additional_inputs with
        unbatched xs), the stale markers would silently reinterpret a batch axis as
        data. Passing ``expected_out_dims`` makes the wrapper raise a clear error on
        the first call instead, before the divergence corrupts a later level.
      - ``__call__`` runs a GraphModule ``combine_fn`` through an interpreter, so
        re-traced nodes keep their meta (annotate regions, recompute tags).
        ``create_hop_joint_graph`` relies on this when scan runs under vmap.
    """

    def __init__(
        self,
        combine_fn: Callable[..., Any],
        in_dims: tuple[Any, ...],
        batch_size: int,
        randomness: str,
        expected_out_dims: tuple[Any, ...] | None = None,
        op_name: str = "associative_scan",
    ) -> None:
        self.combine_fn = combine_fn
        self.in_dims = in_dims
        self.batch_size = batch_size
        self.randomness = randomness
        self.expected_out_dims = expected_out_dims
        self.op_name = op_name
        self.out_dims: tuple[Any, ...] | None = None

    def __call__(self, *args: Any) -> Any:
        outputs, per_slice_out_dims = restore_vmap(
            _maybe_run_with_interpreter(self.combine_fn),
            self.in_dims,
            self.batch_size,
            self.randomness,
        )(*args)
        outputs = pytree.tree_map(
            lambda out, bdim: out.movedim(bdim, -1) if bdim is not None else out,
            outputs,
            per_slice_out_dims,
        )
        out_dims = _batch_dims_as_last_for_scan(per_slice_out_dims)
        if self.expected_out_dims is not None and out_dims != self.expected_out_dims:
            raise RuntimeError(
                f"{self.op_name} under vmap requires the combine_fn outputs to keep "
                "the same batched arguments as its xs inputs, because the outputs are "
                "fed back as inputs on later scan levels. Here they diverge (e.g. "
                "batched additional_inputs with unbatched xs, or a pytree where an "
                "output leaf becomes batched via another leaf): expected output batch "
                f"dims {self.expected_out_dims} but got {out_dims}."
            )
        if self.out_dims is not None and out_dims != self.out_dims:
            raise AssertionError(
                "combine_fn produced inconsistent output batch dims across scan "
                f"steps: {self.out_dims} then {out_dims}"
            )
        self.out_dims = out_dims
        return outputs


def _hop_compile_and_call(fn, args, kwargs=None):
    """Compile and call fn with fullgraph=True for HOP eager execution.

    Pre-activates the fullgraph counter so that compile_wrapper treats this as
    a nested compile.  This avoids erroring when a non-infra dispatch mode
    causes the frame to be skipped — the function still executes eagerly within
    compile_wrapper and returns normally.
    """
    from torch._dynamo.eval_frame import set_fullgraph_compiled_frame_count

    with setup_compilation_env() as backend:
        old_count = set_fullgraph_compiled_frame_count(0)
        try:
            return torch.compile(fn, backend=backend, fullgraph=True)(
                *args, **(kwargs or {})
            )
        finally:
            set_fullgraph_compiled_frame_count(old_count)


def _maybe_compile_and_run_fn(fn, *args):
    if not torch.compiler.is_dynamo_compiling():
        return _hop_compile_and_call(fn, args)
    else:
        return fn(*args)


def reenter_make_fx(fn, subgraph_decomp_table=None):
    from torch.fx.experimental.proxy_tensor import _CURRENT_MAKE_FX_TRACER

    @functools.wraps(fn)
    def wrapped(*args):
        if _CURRENT_MAKE_FX_TRACER is None:
            raise AssertionError(
                "Cannot reenter make_fx when we're not under a make_fx tracing session"
            )
        if subgraph_decomp_table is None:
            gm = _CURRENT_MAKE_FX_TRACER.trace_subgraph(
                _maybe_run_with_interpreter(fn), *args
            )
        else:
            gm = _CURRENT_MAKE_FX_TRACER.trace_subgraph_custom_decomp(
                _maybe_run_with_interpreter(fn), subgraph_decomp_table, *args
            )

        return gm

    return wrapped


def _maybe_reenter_make_fx(fn, subgraph_decomp_table=None):
    from torch.fx.experimental.proxy_tensor import _CURRENT_MAKE_FX_TRACER

    if _CURRENT_MAKE_FX_TRACER is not None:
        return reenter_make_fx(fn, subgraph_decomp_table=subgraph_decomp_table)
    else:

        def _maybe_make_fx_with_fake_mode(fn):
            @functools.wraps(fn)
            def wrapped(*args):
                from torch._guards import detect_fake_mode

                fake_mode = detect_fake_mode(args)
                if fake_mode is None:
                    # we creaeta a fake_mode here to make sure we could
                    # trace the graph with data-dependent calls e.g. .item()
                    return make_fx(
                        fn,
                        tracing_mode="fake",
                        decomposition_table=subgraph_decomp_table,
                    )(*args)
                # Tracing with real if all inputs have been fakfied
                return make_fx(fn, decomposition_table=subgraph_decomp_table)(*args)

            return wrapped

        return _maybe_make_fx_with_fake_mode(fn)


def check_meta_consistency(
    lhs_list: list[torch.Tensor | torch.SymInt | int],
    rhs_list: list[torch.Tensor | torch.SymInt | int],
    lhs_name: str,
    rhs_name: str,
    include_contiguity: bool = True,
) -> None:
    def diff_meta_pairs(
        lhs_list: list[torch.Tensor | torch.SymInt | int],
        rhs_list: list[torch.Tensor | torch.SymInt | int],
    ) -> list[str]:
        def diff_meta(
            lhs: torch.Tensor | torch.SymInt | int,
            rhs: torch.Tensor | torch.SymInt | int,
        ) -> str:
            if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor):
                return ", ".join(
                    diff_tensor_meta(
                        _extract_tensor_metadata(
                            lhs, include_contiguity=include_contiguity
                        ),
                        _extract_tensor_metadata(
                            rhs, include_contiguity=include_contiguity
                        ),
                        check_grad=False,
                    )
                )
            else:

                def _both_int_types(lhs, rhs):
                    return isinstance(lhs, (int, torch.SymInt)) and isinstance(
                        rhs, (int, torch.SymInt)
                    )

                def _both_tensor(lhs, rhs):
                    return isinstance(lhs, torch.Tensor) and isinstance(
                        rhs, torch.Tensor
                    )

                if not _both_int_types(lhs, rhs) and not _both_tensor(lhs, rhs):
                    return f"type: {lhs} vs {rhs}"

            return ""

        # Manually check the device of lhs and rhs as this field is currently not part of TensorMetadata
        def diff_device(
            lhs: torch.Tensor | torch.SymInt | int,
            rhs: torch.Tensor | torch.SymInt | int,
        ) -> str:
            if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor):
                if (
                    rhs.device.type == lhs.device.type
                    and rhs.device.index == lhs.device.index
                ):
                    return ""
                else:
                    return "device"
            return ""

        if len(lhs_list) != len(rhs_list):
            raise torch._dynamo.exc.UncapturedHigherOrderOpError(
                f"Expected {lhs_name} and {rhs_name} to have same number of outputs but got lhs:{lhs_list} and rhs:{rhs_list}"
            )
        all_diffs = []
        for i, (lhs, rhs) in enumerate(zip(lhs_list, rhs_list)):
            if diff := diff_meta(lhs, rhs):
                all_diffs.append(
                    f"pair[{i}] differ in {diff}, where lhs is {lhs} and rhs is {rhs}"
                )
            if diff := diff_device(lhs, rhs):
                all_diffs.append(
                    f"pair[{i}] differ in {diff}, where lhs is {lhs} and rhs is {rhs}"
                )
        return all_diffs

    if all_diffs := diff_meta_pairs(lhs_list, rhs_list):
        diff_str = "\n".join(all_diffs)
        raise torch._dynamo.exc.UncapturedHigherOrderOpError(
            f"Expected {lhs_name} and {rhs_name} to have same metadata but found:\n{diff_str}"
        )


# Thread-local flag to indicate we're inside HOP internal compilation
import threading


_hop_compile_tls = threading.local()


def _in_hop_compile() -> bool:
    return getattr(_hop_compile_tls, "in_hop_compile", False)


@contextmanager
def setup_compilation_env():
    """
    Context manager that sets up proper environment and backend when invoking torch.compile
    inside torch.export region or inside HOP.
    """
    from torch._dynamo.backends.debugging import (
        make_eager_backend_with_torch_function_modes,
    )
    from torch._dynamo.backends.registry import lookup_backend
    from torch.fx.experimental.proxy_tensor import (
        _temp_remove_pre_dispatch_torch_function_mode,
    )

    old_in_hop_compile = getattr(_hop_compile_tls, "in_hop_compile", False)
    _hop_compile_tls.in_hop_compile = True
    try:
        with (
            _set_compilation_env(),
            torch._dynamo.utils.disable_cache_limit(),
            _temp_remove_pre_dispatch_torch_function_mode() as pre_dispatch_mode,
            _temp_remove_metadata_torch_function_mode() as metadata_mode,
        ):
            modes = [
                mode for mode in (pre_dispatch_mode, metadata_mode) if mode is not None
            ]
            if modes:
                yield make_eager_backend_with_torch_function_modes(modes)
            else:
                yield lookup_backend("eager")
    finally:
        _hop_compile_tls.in_hop_compile = old_in_hop_compile


@contextmanager
def _set_compilation_env():
    _old_is_tracing = torch.fx._symbolic_trace._get_is_fx_tracing()
    _old_allow_empty_graphs = torch._dynamo.config.allow_empty_graphs
    _old_capture_scalar_outputs = torch._dynamo.config.capture_scalar_outputs
    # The issue is tracked in https://github.com/pytorch/pytorch/issues/144360: when dynamo finds
    # the top-level frame produces no graph, the default behavior is to fallback to eager.
    # Then when it encounters an inner function, it will try to trace that function again, which is unnecessary.
    # For while_loop, during inspecting the inner call, we trace into the python dispatcher
    # logic, which is not tracable as of today. So the proper fix can be either 1. allow dispatch
    # logic to be dynamo tracable or 2. fixing https://github.com/pytorch/pytorch/issues/144360.
    # but it exposes some bugs in existing tests so we have to have a temporary flag to control
    # the behavior, which allows dynamo to store an empty graph for a frame without falling back to eager
    try:
        # We need to turn off the is_fx_tracing_flag. Remove this flag check from dynamo
        # once we are confident fx tracing works with dynamo.
        torch.fx._symbolic_trace._set_is_fx_tracing(False)
        # pyrefly: ignore [bad-assignment]
        torch._dynamo.config.allow_empty_graphs = True
        torch._dynamo.config.capture_scalar_outputs = True
        yield
    finally:
        torch.fx._symbolic_trace._set_is_fx_tracing(_old_is_tracing)
        torch._dynamo.config.allow_empty_graphs = _old_allow_empty_graphs
        torch._dynamo.config.capture_scalar_outputs = _old_capture_scalar_outputs


# The invariant here is that we always trace the branch with fake tensor
def _maybe_fake_tracing(fn, inputs: list[Any], pre_dispatch):
    fake_mode_det = None
    for inp in pytree.tree_leaves(inputs):
        if is_fake_tensor(inp):
            fake_mode_det = maybe_get_fake_mode(inp)
            break

    fake_mode: AbstractContextManager = nullcontext()
    tracing_mode = "fake"
    if fake_mode_det is not None:
        fake_mode = fake_mode_det
        tracing_mode = "real"

    # Note: we need to turn off proxy tensor mode to avoid tracing infra
    # code that happens in make_fx e.g. we now call as_strided when wrapping tensor
    # as fake tensor.
    with fake_mode, disable_proxy_modes_tracing():
        gm = make_fx(
            fn,
            tracing_mode=tracing_mode,
            pre_dispatch=pre_dispatch,
            _error_on_data_dependent_ops=False,
        )(*inputs)
        if not isinstance(fake_mode, nullcontext) and fake_mode.shape_env is not None:  # type: ignore[attr-defined]
            insert_deferred_runtime_asserts(
                gm,
                fake_mode.shape_env,  # type: ignore[attr-defined]
                "hoo_maybe_fake_tracing",
                export=True,  # type: ignore[attr-defined]
            )
        return gm


def potential_input_alias_or_mutation(gm, inputs, pre_dispatch=False):
    try:
        gm = _maybe_fake_tracing(gm, inputs, pre_dispatch)
    except UnsupportedAliasMutationException:
        # this can happen when nested cond_op is
        # functionalized
        return True
    except Exception as e:
        raise e

    example_inputs = [
        ph.meta.get("val", None) for ph in gm.graph.find_nodes(op="placeholder")
    ]
    (
        inp_inp_alias_map,
        inp_out_alias_map,
        out_out_alias_map,
        inp_mutation,
    ) = check_input_alias_and_mutation(gm, example_inputs)
    return (inp_inp_alias_map, inp_out_alias_map, out_out_alias_map), inp_mutation


def analyze_potential_input_alias_or_mutation(name, aliases, input_mutations):
    if any(len(a) > 0 for a in aliases):
        # TODO: Investigate here further which node is exactly aliasing
        raise RuntimeError(
            f"{name} where aliases appear. "
            + f"In particular, these inputs \
            {set(el for el_map in aliases if len(el_map.keys()) > 0 for el in el_map)} "  # noqa: C401
            + "get aliased. Please ensure that this doesn't happen."
        )
    if len(input_mutations):
        # TODO: Investigate here further which node is exactly mutating the inputs
        raise RuntimeError(
            f"{name} where the inputs are mutated. "
            + f"In particular, these nodes are mutating the inputs \
            {set(el for el in input_mutations)}."  # noqa: C401
            + "Please ensure that this doesn't happen."
        )


def _has_potential_branch_input_mutation(gm, inputs, pre_dispatch=False):
    (
        (_, _, _),
        inp_mutation,
    ) = potential_input_alias_or_mutation(gm, inputs, pre_dispatch)

    return len(inp_mutation) > 0


def has_potential_input_alias_or_mutation(
    gm, inputs, pre_dispatch=False, *, allow_input_input_aliasing=False
):
    (
        (
            inp_inp_alias_map,
            inp_out_alias_map,
            out_out_alias_map,
        ),
        inp_mutation,
    ) = potential_input_alias_or_mutation(gm, inputs, pre_dispatch)
    return (
        any(
            (
                len(inp_inp_alias_map) > 0 and not allow_input_input_aliasing,
                len(inp_out_alias_map) > 0,
                len(out_out_alias_map) > 0,
            )
        ),
        len(inp_mutation) > 0,
    )


def _collect_fake_inputs(inputs):
    from torch._subclasses.fake_tensor import FakeTensor

    # Get the example values of the inputs.
    inputs_fake: list[FakeTensor | torch.Tensor | int] = []
    for inp in inputs:
        if isinstance(inp, (torch.fx.proxy.Proxy, torch.fx.node.Node)):
            inp = inp.node if isinstance(inp, torch.fx.proxy.Proxy) else inp
            if hasattr(inp, "meta"):
                val = inp.meta["example_value"]
                if isinstance(val, torch.Tensor):
                    if torch._C._functorch.is_batchedtensor(
                        val
                    ) or torch._C._functorch.is_functionaltensor(val):
                        # This case is for batched or functional tensors
                        # Unwrap the tensors
                        while torch._C._functorch.is_batchedtensor(
                            val
                        ) or torch._C._functorch.is_functionaltensor(val):
                            val = torch._C._functorch.get_unwrapped(val)
                        if not is_fake_tensor(val):
                            raise AssertionError(
                                f"Expected FakeTensor after unwrapping, got {type(val)}"
                            )
                        inputs_fake.append(val)
                    elif is_traceable_wrapper_subclass(val):
                        for attr_name in val.__tensor_flatten__()[0]:
                            unwrapped_input = getattr(val, attr_name)
                            if not isinstance(unwrapped_input, torch.Tensor):
                                continue
                            if not is_fake_tensor(unwrapped_input):
                                raise AssertionError(
                                    f"Expected FakeTensor after unwrapping, got {type(unwrapped_input)}"
                                )
                            inputs_fake.append(unwrapped_input)
                    else:
                        # This is the standard case of a TensorVariable
                        if not is_fake_tensor(val):
                            raise AssertionError(
                                f"Expected FakeTensor, got {type(val)}"
                            )
                        inputs_fake.append(val)
                else:
                    # This case is for SymInts and other non-Tensor elements
                    if isinstance(val, torch.Tensor):
                        raise AssertionError(f"Expected non-Tensor, got {type(val)}")
                    inputs_fake.append(val)
        else:
            # This case is for ints
            if not isinstance(inp, int):
                raise AssertionError(f"Expected int, got {type(inp)}")
            inputs_fake.append(inp)

    return inputs_fake


def _check_alias(
    graph_module, inputs_fake, name, pre_dispatch, *, allow_input_input_aliasing=False
):
    """Raise for aliasing that auto-functionalization does not repair.

    The aliasing half of :func:`_check_alias_and_mutation`, which that path cannot use
    because it rejects input mutation as well, minus the one case auto-functionalization
    makes safe: an output aliasing a *mutated* input aliases the clone functionalization
    inserts for that base, not the caller's tensor.  An output aliasing an input that is
    not mutated gets no such clone, so its address stays undefined.
    """
    (
        (inp_inp_alias_map, inp_out_alias_map, out_out_alias_map),
        inp_mutation,
    ) = potential_input_alias_or_mutation(graph_module, inputs_fake, pre_dispatch)
    mutated = set(inp_mutation)
    if (
        (len(inp_inp_alias_map) > 0 and not allow_input_input_aliasing)
        or any(inp not in mutated for inp in inp_out_alias_map)
        or len(out_out_alias_map) > 0
    ):
        raise RuntimeError(f"{name} might be aliasing the input or the output!")


def _check_alias_and_mutation(
    graph_module, inputs_fake, name, pre_dispatch, *, allow_input_input_aliasing=False
):
    aliases, inp_mutation = has_potential_input_alias_or_mutation(
        graph_module,
        inputs_fake,
        pre_dispatch=pre_dispatch,
        allow_input_input_aliasing=allow_input_input_aliasing,
    )
    if aliases:
        raise RuntimeError(f"{name} might be aliasing the input or the output!")
    if inp_mutation:
        raise RuntimeError(f"{name} might be modifying the input!")


def unique_graph_id(proxy_mode, prefix):
    """Returns a unique name and id for a graph to be added to a proxy_mode tracer"""
    # There are probably better ways - I know that create_arg has some self incrementing name
    # magic to it, but since we explicitly have to get the name for register_module,
    # I was not sure how to do that. This kinda simulates it.
    return unique_graph_name_with_root(proxy_mode.tracer.root, prefix)


def unique_graph_name_with_root(
    root: torch.fx.GraphModule, prefix: str
) -> tuple[int, str]:
    next_name = None
    i = 0
    # pyrefly: ignore [bad-assignment]
    while not next_name:
        candidate = f"{prefix}_{i}"
        if hasattr(root, candidate):
            i += 1
        else:
            next_name = candidate
    return i, next_name


def _from_fun(t):
    from torch._functorch.aot_autograd import from_fun

    if isinstance(t, torch.Tensor):
        if t.dtype != torch.bool:
            return torch.empty_strided(
                t.size(),
                t.stride(),
                dtype=t.dtype,
                requires_grad=t.requires_grad,
                device=t.device,
            )
        else:
            # clone of a functional tensor produces a functional tensor
            # but we want to avoid it so we clone a non-functional version
            maybe_unfunc_t = t
            if isinstance(t, FunctionalTensor):
                torch._sync(t)
                maybe_unfunc_t = from_fun(t)
            elif torch._is_functional_tensor(t):
                # need to handle both types of functionalization here:
                # these are the tensors that came from the user,
                # which could be either FunctionalTensorWrapper or FunctionalTensor
                torch._sync(t)
                maybe_unfunc_t = torch._from_functional_tensor(t)
            # pyrefly: ignore[missing-attribute]
            return maybe_unfunc_t.clone()
    return t


def clone_outputs_aliasing_inputs(args):
    input_storage = {
        StorageWeakRef(arg._typed_storage())
        for arg in args
        if isinstance(arg, torch.Tensor)
    }

    def maybe_clone(t):
        if (
            isinstance(t, torch.Tensor)
            and StorageWeakRef(t._typed_storage()) in input_storage
        ):
            return t.clone()
        return t

    return maybe_clone


def query_requires_grad(t: torch.Tensor) -> bool:
    """requires_grad of ``t``, looking through a functional wrapper.

    A FunctionalTensor does not carry the autograd metadata of the tensor it
    wraps, so asking it directly reports False for something that does require
    grad. This matters when the joint is traced with functionalization active.
    """
    if torch._is_functional_tensor(t):
        t = torch._from_functional_tensor(t)
    return t.requires_grad


def prepare_fw_with_masks(fn):
    def fw_with_masks(*args):
        fw_out = fn(*args)
        return fw_out, [
            bool(isinstance(ret, torch.Tensor) and query_requires_grad(ret))
            for ret in fw_out
        ]

    return fw_with_masks


def prepare_fw_with_masks_all_requires_grad(fn):
    def fw_with_masks(*args):
        fw_out = fn(*args)
        # Note [force all outputs to be require grad]
        # Instead of using the original fn, we set the output of original
        # fn to all require grad. This is consistent with the behavior
        # of autograd.Function, where if any one of the inputs requires grad
        # all output will be require grad. This also makes the downstream
        # require_gradness reasoning much easier.
        if pytree.tree_any_only(torch.Tensor, lambda t: t.requires_grad, args):
            fw_out = pytree.tree_map_only(
                torch.Tensor,
                lambda x: x.requires_grad_(True) if x.dtype.is_floating_point else x,
                fw_out,
            )

        return fw_out, pytree.tree_map_only(torch.Tensor, query_requires_grad, fw_out)

    return fw_with_masks


# This function replaces None gradients with all-zero gradients.
# `None` gradients are problematic for CUDA graphs. Those gradients are
# replaced with an all-zero tensor for better optimization
def unmask_none_gradients(grads, operands):
    allowed_types = (torch.Tensor, int, torch.SymInt)
    if not all(isinstance(o, allowed_types) for o in operands):
        raise AssertionError(
            f"operands can only be of {allowed_types} but got {[type(o) for o in operands]}"
        )

    unmasked_grads = []
    for g, o in zip(grads, operands):
        if g is not None:
            unmasked_grads.append(g)
        else:
            # In case the operand is an int or a torch.SymInt, return None
            # This can happen for lifted_arguments. E.g., the shapes of a dynamic tensor are lifted and passed
            # as additional arguments
            unmasked_grads.append(
                torch.zeros_like(o) if isinstance(o, torch.Tensor) else None
            )

    return unmasked_grads


def _maybe_fake_prop_ignore_unbacked(fn, args):
    with suspend_functionalization(), disable_functional_mode():
        with disable_proxy_modes_tracing():
            unfunc_args = [_from_fun(arg) for arg in args]
        with ExitStack() as ctx_stack:
            ctx_stack.enter_context(
                torch.utils._python_dispatch._disable_current_modes()
            )
            if (fake_mode := detect_fake_mode(unfunc_args)) is not None:
                ctx_stack.enter_context(fake_mode)
                if fake_mode.shape_env is not None:
                    ctx_stack.enter_context(
                        fake_mode.shape_env.ignore_fresh_unbacked_symbols()
                    )
            return fn(*unfunc_args)


def redirect_to_mode(hop: OperatorBase, mode):
    """Utility for redispatching HOP to underlying mode

    Args:
        hop: The HOP to redispatch
        mode: The mode to redispatch to

    Returns:
        A decorated function that implements the HOP for the given mode
    """

    @hop.py_impl(mode)
    def impl(mode, *args, **kwargs):
        return mode.__torch_dispatch__(hop, [], args, kwargs)

    return impl


# TODO: The parameter use_output_and_grad_bw is required because some operations
# that utilize this function, such as the while_loop, may require (grad, fwd_outputs)
def create_fw_bw_graph(fn, use_output_and_grad_bw, fw_inputs, fw_outputs):
    from torch._functorch.aot_autograd import AOTConfig, create_joint

    # Note:[HOP create fw_bw graph] We create "clean" environments for make_fx by suspending all dispatch keys
    # between Autograd and Python key. Currently, we only suspend functionalization but more can be
    # added when required. Will encounter two problems if we don't suspend functionalization:
    #
    # 1. make_fx fails to capture operations on input: the inputs are wrapped as _to_functional_tensor_wrapper,
    # but they will be unwrapped before entering ProxyTorchDispatchMode as part of the dispatching.
    # However, it's the outside wrapper that tracer creates proxies for. This casuses tracer fail to
    # fetch the proxy for the inputs and fail to capture any operations on them.
    #
    # 2. make_fx fails to capture output: the outputs after ProxyTorchDispatchMode are further
    # wrapped as FunctionalTensorWrapper in Functionalize key after return. However, the tracer
    # only associates the inner tensor with proxy in ProxyTorchDispatchMode. Therefore,
    # when creating the output node, it fails to associate the wrapped tensor with its proxy.
    # Instead, it will create _tensor_constant as output.

    dummy_aot_config = AOTConfig(
        fw_compiler=None,  # type: ignore[arg-type]
        bw_compiler=None,  # type: ignore[arg-type]
        partition_fn=None,  # type: ignore[arg-type]
        decompositions={},
        num_params_buffers=0,
        aot_id=0,
        keep_inference_input_mutations=False,
    )

    example_grad = [_from_fun(out) for out in fw_outputs]
    num_grads = len(example_grad)
    fw_graph = _maybe_reenter_make_fx(fn)(*fw_inputs)

    def joint_fn(*joint_operands_grads):
        if use_output_and_grad_bw:
            grads = joint_operands_grads[0]
            inputs = joint_operands_grads[1][-1:]
        else:
            grads = joint_operands_grads[:num_grads]
            inputs = joint_operands_grads[num_grads:]

        joint = create_joint(prepare_fw_with_masks(fn), aot_config=dummy_aot_config)
        _, grads = joint(
            list(inputs),
            [grad for grad in grads if grad is not None and grad.requires_grad],
        )

        # Unmask None gradients to all-zero gradients
        unmasked_grads = unmask_none_gradients(grads, inputs)

        # In order to keep map functional for backward graph,
        # we clone outputs that are aliasing inputs
        maybe_clone = clone_outputs_aliasing_inputs(joint_operands_grads)

        return pytree.tree_map(maybe_clone, unmasked_grads)

    if use_output_and_grad_bw:
        example_xs_out = list(fw_inputs) + list(fw_outputs)
        joint_graph = _maybe_reenter_make_fx(joint_fn)(
            (list(example_grad), list(example_xs_out))
        )
    else:
        example_xs_out = list(fw_inputs)
        joint_graph = _maybe_reenter_make_fx(joint_fn)(
            *(list(example_grad) + list(example_xs_out))
        )

    return fw_graph, joint_graph


def _unstack_pytree(xs):
    flat_xs, inspec = pytree.tree_flatten(xs)
    if not all(isinstance(xs, torch.Tensor) for xs in flat_xs):
        raise RuntimeError(f"Leaves of xs must be Tensor {flat_xs}")

    if not all(xs.shape[0] == flat_xs[0].shape[0] for xs in flat_xs):
        raise RuntimeError(
            f"Leaves of xs must have same leading dimension size {[xs.shape for xs in flat_xs]}"
        )

    a = zip(*flat_xs)

    pytrees = [pytree.tree_unflatten(tuple, inspec) for tuple in a]
    return pytrees


def _stack_pytree(pytrees):
    flat_out = []
    out_spec = None
    for pt in pytrees:
        flat_pt, out_spec = pytree.tree_flatten(pt)
        flat_out.append(flat_pt)
    if out_spec is None:
        raise AssertionError("out_spec cannot be None")
    b = zip(*flat_out)
    stacked_out = []
    for leaves in b:
        if all(isinstance(leaf, torch.Tensor) for leaf in leaves):
            stacked_out.append(torch.stack(leaves))
        elif all(leaf is None for leaf in leaves):
            # Backward graph can return None output when forward inputs doesn't require grad.
            # When we eagerly execute backward graph, we need to call _stack_pytree on its output,
            # therefore we need to deal with None output.
            stacked_out.append(None)  # type: ignore[arg-type]
        else:
            raise RuntimeError(f"Cannot stack {leaves}.")
    return pytree.tree_unflatten(stacked_out, out_spec)


# We cannot call save_for_backward for symints. This helper function
# can be used to save symints as direct attributes of ctx in autograd.Function.
#
# For example, if args = (x, y, s0, z, s1),
# save_values_for_backward will partition the args into two lists, and a bookkeeping list pos:
#   partitioned_args[0] = (x, y, z)
#   partitioned_args[1] = (s0, s1)
#   pos = (0, 0, 1, 0, 1)
# pos list keeps track of which partition the args
# is partitioned into in order to recover it in saved_values.
#
# In saved_values, we can recover the original args by:
# iterating over the pos list and pop one item from the front of partitioned_args[pos[i]].
# We use t_idx and s_idx to keep track of the next index of the item we are going to pop for the two lists.
def save_values_for_backward(ctx, args):
    if not all(
        isinstance(arg, (torch.Tensor, torch.SymInt, int, type(None), FakeScriptObject))
        or is_custom_class(type(arg))
        for arg in args
    ):
        raise AssertionError(f"Invalid arg types in {args}")
    partitioned_args: list[Any] = [[], []]
    pos = []
    for arg in args:
        idx = 0 if isinstance(arg, torch.Tensor) else 1
        partitioned_args[idx].append(arg)
        pos.append(idx)

    if hasattr(ctx, "non_tensor_args"):
        raise AssertionError("ctx already has non_tensor_args attribute.")
    if hasattr(ctx, "pos"):
        raise AssertionError("ctx already has pos attribute.")
    ctx.save_for_backward(*partitioned_args[0])
    ctx.non_tensor_args = partitioned_args[1]
    ctx.pos = pos


def saved_values(ctx):
    args = []
    t_idx = 0
    s_idx = 0
    saved_tensors = ctx.saved_tensors
    for p in ctx.pos:
        if p == 0:
            args.append(saved_tensors[t_idx])
            t_idx += 1
        else:
            args.append(ctx.non_tensor_args[s_idx])
            s_idx += 1
    if t_idx + s_idx != len(ctx.pos):
        raise AssertionError(
            f"t_idx ({t_idx}) + s_idx ({s_idx}) != len(ctx.pos) ({len(ctx.pos)})"
        )
    return tuple(args)


def split_into_chunks(iterable: Sequence[Any], chunk_sizes: list[int]) -> list[Any]:
    if sum(chunk_sizes) != len(iterable):
        raise AssertionError(
            f"the sum of all chunks ({sum(chunk_sizes)}) needs to match the length of the iterable ({len(iterable)})."
        )
    elements = []
    idx = 0
    for size in chunk_sizes:
        elements.append(iterable[idx : idx + size])
        idx += size
    return elements


def _clone_aliasing_output(inputs: Sequence[Any], outputs: Sequence[Any]):
    # For tensors whose grad is None, create zero tensors as gradients
    # This invariant is useful for cudagraph.

    # Elimitate input-output, output-output aliasing
    seen_input_storages = {
        StorageWeakRef(t._typed_storage())
        for t in inputs
        if isinstance(t, torch.Tensor)
    }
    seen_output_storages = set()
    final_outputs = []
    for out in outputs:
        if isinstance(out, torch.Tensor):
            out_storage = StorageWeakRef(out._typed_storage())
            if (
                out_storage in seen_input_storages
                or out_storage in seen_output_storages
            ):
                out = out.clone()
            seen_output_storages.add(StorageWeakRef(out._typed_storage()))
        final_outputs.append(out)
    return final_outputs


def create_bw_fn(
    fn: Callable, args: tuple[Any, ...], return_fw_outputs: bool = False
) -> Callable:
    """
    For a fn that accepts flat inputs and returns flat outputs:
        fw_out = fn(*args),
    this function returns:
        grad_args = bw_fn(*args_and_grad_output)
    with the following invariants:
      1. args + fw_out has an 1-1 correspondence to args_and_grad_output
      2. grad_args has an 1-1 corresponsence to args
      3. for tensor arg whose requires_grad is False, its corresponding grad in
         grad_args will be a zero tensor with the same shape.
    """

    from torch._functorch.aot_autograd import AOTConfig, create_joint

    # pyrefly: ignore [missing-module-attribute]
    from torch._higher_order_ops.utils import prepare_fw_with_masks_all_requires_grad

    dummy_aot_config = AOTConfig(
        fw_compiler=None,  # type: ignore[arg-type]
        bw_compiler=None,  # type: ignore[arg-type]
        partition_fn=None,  # type: ignore[arg-type]
        decompositions={},
        num_params_buffers=0,
        aot_id=0,
        keep_inference_input_mutations=False,
    )
    n_primals = len(args)

    bw_fn = create_joint(
        prepare_fw_with_masks_all_requires_grad(fn), aot_config=dummy_aot_config
    )

    def flat_fn(*args_and_grad_outs):
        primals = args_and_grad_outs[:n_primals]
        tangents = args_and_grad_outs[n_primals:]
        fw_outs, grad_args = bw_fn(primals, tangents)
        if len(args) != len(grad_args):
            raise AssertionError(
                f"Expected {len(args)} grad_args, got {len(grad_args)}"
            )

        # For tensors whose grad is None, create zero tensors as gradients
        # This invariant is useful for cudagraph.
        grad_args = [
            torch.zeros_like(arg)
            if isinstance(arg, torch.Tensor) and grad is None
            else grad
            for grad, arg in zip(grad_args, primals)
        ]

        final_grads = _clone_aliasing_output(args_and_grad_outs, grad_args)
        if return_fw_outputs:
            return *fw_outs, *final_grads
        return final_grads

    return flat_fn


def get_dummy_aot_autograd_config():
    from torch._functorch.aot_autograd import AOTConfig

    return AOTConfig(
        fw_compiler=None,  # type: ignore[arg-type]
        bw_compiler=None,  # type: ignore[arg-type]
        partition_fn=None,  # type: ignore[arg-type]
        decompositions={},
        num_params_buffers=0,
        aot_id=0,
        keep_inference_input_mutations=False,
    )


# Slices off the first element of a given dimension. Used to build a
# representative single slice for subgraph tracing of control-flow ops.
# When `dim` has size 0 (e.g. a zero-length scan) there is no real slice to
# take, so return an uninitialized tensor with `dim` removed.
def first_slice_copy(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
    if t.shape[dim] == 0:
        shape = list(t.shape)
        del shape[dim]
        return t.new_zeros(shape)
    return torch.select_copy(t, dim, 0)


# Returns a mask whether a list element is a tensor or not
def get_tensor_mask(tensor_list: Iterable[Any]) -> list[bool]:
    return [bool(isinstance(v, torch.Tensor)) for v in tensor_list]


def mask_list(
    mask: list[bool], inp: list[Any], other: list[Any] | None = None
) -> list[Any]:
    # Masks elements on an `inp` list.
    # If other is None, then the elements of the `inp` list where the mask is False are removed
    # If other is not None, then the elements of the `inp` list where the mask is False are
    # replaced with the elements of the `other` list
    if len(mask) != len(inp):
        raise AssertionError(
            f"The length of the mask ({len(mask)}) needs to be identical to the length of the input ({len(inp)})"
        )
    if other is not None:
        if len(inp) != len(other):
            raise AssertionError(
                f"If an input and an other list is provided, they need to have the same length ({len(inp)} != {len(other)})"
            )
        return [i if m else o for m, i, o in zip(mask, inp, other)]
    else:
        return [i for m, i in zip(mask, inp) if m]


def first_slice_copy_with_grad(li: Iterable[Any]) -> list[Any]:
    # First_slice_copy does not keep the original requires_grad flag,
    # but we need it for materialize_as_graph
    # in order to compute the correct gradients
    # The reason why first_slice_copy doesn't keep requires_grad flag is
    # because it's called in torch.autograd.Function.backward/forward.
    slc = [first_slice_copy(x).requires_grad_(x.requires_grad) for x in li]
    return slc


# Reports the difference between meta of two tensors in a string
def diff_tensor_meta(
    meta1: TensorMetadata, meta2: TensorMetadata, check_grad=True
) -> list[str]:
    from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

    pair_diffs = []
    for meta_name in TensorMetadata._fields:
        if not check_grad and meta_name == "requires_grad":
            continue
        val1 = getattr(meta1, meta_name)
        val2 = getattr(meta2, meta_name)
        try:
            if val1 != val2:
                pair_diffs.append(f"'{meta_name}: {val1} vs {val2}'")
        except GuardOnDataDependentSymNode:
            pair_diffs.append(f"'{meta_name}: {val1} vs {val2}'")
            continue
    return pair_diffs


# Note [lifted arg types in hop]
# For dynamoed hops, we automatically lift the free symbols in tensors as arguments.
# This has implications for the types of lifted args for different dispatch keys:
#   1. functionalization, FakeTensorMode, ProxyTorchDispatchMode, Autograd need to support torch.Symint
#      lifted args because it's on the path of torch.compile(dynamic=True).
#   2. functionalization, FakeTensorMode, ProxyTorchDispatchMode, Autograd, CompositeExplicitAutograd need
#      to support int arguments. In the eager run case, we re-trace the subgraph in AutogradKey, so inner
#      hops may receive int inputs from the shape of outer tensor inputs.
#      However, CompositeExplicitAutograd won't receive SymInt inputs because it only accepts real tensor inputs.
def validate_subgraph_args_types(
    lifted_args: tuple[Any, ...] | list[Any],
    extra_allowed_types: tuple[type, ...] = (),
    *,
    is_allowed: Callable[[Any], bool] | None = None,
    hop_name: str | None = None,
):
    """Check that ``lifted_args`` are of ``allowed_types`` below, or of
    ``extra_allowed_types``, or pass ``is_allowed``. ``hop_name`` names the HOP
    in the error."""
    # Proxy: symbolic re-tracing replays calls with proxies, e.g. when a
    # cached GraphModule is unpickled (_deserialize_graph_module).
    allowed_types = (torch.Tensor, int, torch.SymInt, torch.fx.Proxy)
    allowed_types += extra_allowed_types
    if not all(
        isinstance(arg, allowed_types) or (is_allowed is not None and is_allowed(arg))
        for arg in lifted_args
    ):
        prefix = f"{hop_name} operands " if hop_name else ""
        raise AssertionError(
            f"{prefix}{lifted_args} can only be of {allowed_types} but got {tuple(type(arg) for arg in lifted_args)}"
        )


# TODO: Return a more detailed information as to which node
# causes a mutation or an alias. This may requires a per operator tensor version checking
def check_input_alias_and_mutation(
    gm: torch.fx.GraphModule,
    fake_args: list[FakeTensor],
) -> tuple[dict[int, int], dict[int, int], dict[int, int], list[int]]:
    (
        inp_inp_alias_map,
        inp_out_alias_map,
        out_out_alias_map,
        mutated_inputs,
    ) = check_input_alias_and_mutation_return_outputs(gm)[:-1]
    # pyrefly: ignore [bad-return]
    return inp_inp_alias_map, inp_out_alias_map, out_out_alias_map, mutated_inputs


def _tensor_storage(t) -> StorageWeakRef:
    return StorageWeakRef(t._typed_storage())


def _get_example_value(n):
    if not isinstance(n, torch.fx.Node):
        return n
    if "val" in n.meta:
        return n.meta["val"]
    if "example_value" in n.meta:
        return n.meta["example_value"]
    return None


def get_graph_output_example_values(gm: torch.fx.GraphModule) -> list[Any]:
    output_node = gm.graph.find_nodes(op="output")[0]
    return [_get_example_value(n) for n in pytree.tree_flatten(output_node.args[0])[0]]


def _walk_graph_module_values(value: Any) -> Iterable[torch.fx.GraphModule]:
    if isinstance(value, torch.fx.GraphModule):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_graph_module_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_graph_module_values(item)


def _iter_nested_graph_modules(
    gm: torch.fx.GraphModule, node: torch.fx.Node
) -> Iterable[torch.fx.GraphModule]:
    # Child graphs reach a node as a get_attr submodule or as a (possibly
    # container-nested) HOP arg/kwarg, same pattern as effect scanning.
    if node.op == "get_attr":
        attr = getattr(gm, node.target, None)
        if isinstance(attr, torch.fx.GraphModule):
            yield attr
    for arg in (*node.args, *node.kwargs.values()):
        yield from _walk_graph_module_values(arg)


def _record_mutated_storage(
    arg_val: Any,
    inp_storage_map: dict[StorageWeakRef, int],
    mutated_inputs: list[int],
) -> None:
    if not isinstance(arg_val, torch.Tensor):
        return
    storage = _tensor_storage(arg_val)
    if storage in inp_storage_map:
        mutated_inputs.append(inp_storage_map[storage])


def _record_mutated_storage_leaves(
    arg: Any,
    inp_storage_map: dict[StorageWeakRef, int],
    mutated_inputs: list[int],
) -> None:
    """Record write args that may be Tensor, Tensor lists, or optional None."""
    for leaf in pytree.tree_leaves(arg):
        if leaf is None:
            continue
        val = _get_example_value(leaf) if isinstance(leaf, torch.fx.Node) else leaf
        _record_mutated_storage(val, inp_storage_map, mutated_inputs)


def _resolve_node_value_for_schema(gm: torch.fx.GraphModule, value: Any) -> Any:
    if not isinstance(value, torch.fx.Node):
        return value
    if value.op == "get_attr" and isinstance(value.target, str):
        return getattr(gm, value.target)
    return _get_example_value(value)


def _mutated_indices_str(
    gm: torch.fx.GraphModule, seen: set[int] | None = None
) -> str:
    placeholders = [
        _get_example_value(n)
        for n in gm.graph.find_nodes(op="placeholder")
        if isinstance(n, torch.fx.Node) and "val" in n.meta
    ]
    inp_storage_map = {
        _tensor_storage(inp): i
        for i, inp in enumerate(placeholders)
        if isinstance(inp, torch.Tensor)
    }
    idxs = list(
        dict.fromkeys(_collect_mutated_input_indices(gm, inp_storage_map, seen))
    )
    return ",".join(str(i) for i in idxs)


def _try_hop_schema(
    gm: torch.fx.GraphModule,
    node: torch.fx.Node,
    seen: set[int] | None = None,
) -> Any | None:
    if not isinstance(node.target, HigherOrderOperator):
        return None
    if not _has_gen_schema(node.target):
        return None
    try:
        fake_args = pytree.tree_map(
            lambda x: _resolve_node_value_for_schema(gm, x), node.args
        )
        fake_kwargs = pytree.tree_map(
            lambda x: _resolve_node_value_for_schema(gm, x), node.kwargs
        )
        # while_loop/map mark writes via mutated_arg_indices; infer from the
        # body GraphModule when the FX node has not been functionalized yet.
        if not fake_kwargs.get("mutated_arg_indices"):
            try:
                params = inspect.signature(type(node.target).gen_schema).parameters
            except (TypeError, ValueError):
                params = {}
            if "mutated_arg_indices" in params:
                body_gms = [
                    leaf
                    for leaf in pytree.tree_leaves(fake_args)
                    if isinstance(leaf, torch.fx.GraphModule)
                ]
                if body_gms:
                    fake_kwargs = {
                        **fake_kwargs,
                        "mutated_arg_indices": _mutated_indices_str(
                            body_gms[-1], seen
                        ),
                    }
        return node.target.gen_schema(*fake_args, **fake_kwargs)
    except Exception:
        return None


def _schema_write_args(
    schema: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Iterable[Any]:
    """Yield call-site args that schema marks is_write.

    HopSchema arguments are flattened leaves (see HopSchemaGenerator); FX
    ``node.args`` still hold containers (e.g. cond operands tuple). Flatten
    via the schema tree_spec / filtered kwargs before pairing. OpOverload
    schemas bind with zip_schema so kwarg-only writes are included.
    """
    if isinstance(schema, HopSchema) and schema.tree_spec is not None:
        schema_kwarg_names = {a.name for a in schema.arguments if a.kwarg_only}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in schema_kwarg_names}
        flat_args = pytree.tree_flatten((args, filtered_kwargs))[0]
        if len(flat_args) != len(schema.arguments):
            flat_args = pytree.tree_flatten((args, {}))[0]
        if len(flat_args) != len(schema.arguments):
            return
        for arg_schema, arg in zip(schema.arguments, flat_args):
            if arg_schema.is_write:
                yield arg
        return

    try:
        pairs = list(zip_schema(schema, args, kwargs))
    except AssertionError:
        return
    for arg_schema, arg in pairs:
        if arg_schema.is_write:
            yield arg


def _collect_mutated_input_indices(
    gm: torch.fx.GraphModule,
    inp_storage_map: dict[StorageWeakRef, int],
    seen: set[int] | None = None,
) -> list[int]:
    """Indices into ``gm`` placeholders whose storages are written.

    Scans OpOverload ``is_write`` args (including kwarg Tensor lists), nested
    HOP schemas when available (flattened via ``HopSchema.tree_spec``), and
    recurses into nested HOP / get_attr GraphModules so nested ``cond``
    mutations are visible to the outer schema
    (https://github.com/pytorch/pytorch/issues/201742).
    """
    if seen is None:
        seen = set()
    if id(gm) in seen:
        return []
    seen.add(id(gm))

    mutated_inputs: list[int] = []
    for node in gm.graph.nodes:
        if node.op == "call_function":
            schema = None
            if isinstance(node.target, OpOverload):
                schema = node.target._schema
            else:
                schema = _try_hop_schema(gm, node, seen)
            if schema is not None:
                for arg in _schema_write_args(schema, node.args, node.kwargs):
                    _record_mutated_storage_leaves(
                        arg, inp_storage_map, mutated_inputs
                    )

        for sub_gm in _iter_nested_graph_modules(gm, node):
            sub_placeholders = [
                _get_example_value(n)
                for n in sub_gm.graph.find_nodes(op="placeholder")
                if isinstance(n, torch.fx.Node) and "val" in n.meta
            ]
            sub_inp_storage_map = {
                _tensor_storage(inp): i
                for i, inp in enumerate(sub_placeholders)
                if isinstance(inp, torch.Tensor)
            }
            for idx in _collect_mutated_input_indices(
                sub_gm, sub_inp_storage_map, seen
            ):
                _record_mutated_storage(
                    sub_placeholders[idx], inp_storage_map, mutated_inputs
                )

    return mutated_inputs


def check_input_alias_and_mutation_return_outputs(
    gm: torch.fx.GraphModule,
) -> tuple[
    dict[int, int],
    dict[int, int],
    dict[int, int],
    list[int],
    tuple[Any, ...] | list[Any],
]:
    fake_args = [
        _get_example_value(n)
        for n in gm.graph.find_nodes(op="placeholder")
        if isinstance(n, torch.fx.Node) and "val" in n.meta
    ]
    outputs = get_graph_output_example_values(gm)

    # We need to analyze the original fake_args to detect
    # inp-inp alias.
    inp_storage_map = {
        _tensor_storage(inp): i
        for i, inp in enumerate(fake_args)
        if isinstance(inp, torch.Tensor)
    }
    out_storage_map = {
        _tensor_storage(out): i
        for i, out in enumerate(outputs)
        if isinstance(out, torch.Tensor)
    }
    inp_inp_alias_map = {
        i: inp_storage_map[_tensor_storage(inp)]
        for i, inp in enumerate(fake_args)
        if isinstance(inp, torch.Tensor) and inp_storage_map[_tensor_storage(inp)] != i
    }
    out_out_alias_map = {
        i: out_storage_map[_tensor_storage(out)]
        for i, out in enumerate(outputs)
        if isinstance(out, torch.Tensor) and out_storage_map[_tensor_storage(out)] != i
    }
    inp_out_alias_map = {
        i: out_storage_map[_tensor_storage(inp)]
        for i, inp in enumerate(fake_args)
        if isinstance(inp, torch.Tensor) and _tensor_storage(inp) in out_storage_map
    }
    mutated_inputs = list(
        dict.fromkeys(_collect_mutated_input_indices(gm, inp_storage_map))
    )

    return (
        inp_inp_alias_map,
        inp_out_alias_map,
        out_out_alias_map,
        mutated_inputs,
        outputs,
    )


registered_hop_fake_fns: dict[torch._ops.OpOverload, Callable] = {}

# Set skip_cache=True for HOPs that should not be cached in FakeTensorMode
# (previously these ops were registered with .py_impl(FakeTensorMode)) and
# were never cached so we are just preserving original behaviour
hops_that_skip_faketensor_cache: set[torch._ops.OpOverload] = set()


F = TypeVar("F", bound=Callable)
_P = ParamSpec("_P")


@overload
def register_fake(
    hop, fn: None = None, *, skip_cache: bool = ...
) -> Callable[[F], F]: ...


@overload
def register_fake(hop, fn: F, *, skip_cache: bool = ...) -> F: ...


def register_fake(hop, fn=None, *, skip_cache=False):
    """
    Register a fake function for a HOP. This is conceptually equivalent of the
    register_fake utility for the custom ops. Install both a FakeTensorMode
    handler and a DispatchKey.Fake kernel, which call the function with the
    fake mode active.

    Set skip_cache=True to keep a HOP's fake output out of the FakeTensorMode
    cache -- either to preserve the historical uncached behavior of
    py_impl(FakeTensorMode), or because its outputs alias in ways the cache
    cannot reconstruct (e.g. auto_functionalized).
    """
    if hop in registered_hop_fake_fns:
        raise AssertionError(f"hop {hop} already registered in registered_hop_fake_fns")

    def register(func: F) -> F:
        from torch._subclasses.fake_tensor import FakeTensorMode

        redirect_to_mode(hop, FakeTensorMode)

        @hop.py_impl(torch._C.DispatchKey.Fake)
        @_fake_mode_handler
        def cpp_fake_tensor_mode(mode, *args, **kwargs):
            flat_args, args_spec = pytree.tree_flatten((args, kwargs))
            flat_args, _ = _validate_and_convert_non_fake_tensors(
                mode,
                hop,
                mode.fake_tensor_converter,
                flat_args,
                args_spec,
            )
            args, kwargs = pytree.tree_unflatten(flat_args, args_spec)
            ignore_unbacked = (
                contextlib.nullcontext()
                if mode.shape_env is None
                else mode.shape_env.ignore_fresh_unbacked_symbols()
            )
            with mode, ignore_unbacked:
                return func(*args, **kwargs)

        registered_hop_fake_fns[hop] = func
        if skip_cache:
            hops_that_skip_faketensor_cache.add(hop)
        return func

    if fn is None:
        return register
    return register(fn)


class SubgraphCallableWrapper:
    """
    Wraps a callable while preserving the original subgraph identity for
    fake tensor caching. Without this, passing a plain closure to
    invoke_subgraph would bypass the dispatch cache entirely.
    """

    def __init__(self, fn, subgraph):
        self.fn = fn
        self.subgraph = subgraph
        self._boxed_call = getattr(subgraph, "_boxed_call", False)

    def __hash__(self):
        return id(self.subgraph)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class FunctionalizeCtxWrapper(SubgraphCallableWrapper):
    """Functionalizes a subgraph and optionally returns selected input updates.

    Each update is a new tensor; the original input is not mutated.
    """

    # Prevents PYTORCH_TEST_WITH_DYNAMO=1 test failures
    @torch._disable_dynamo
    def __init__(self, ctx, subgraph, mutated_input_indices=()):
        super().__init__(subgraph, subgraph)
        self.ctx = ctx
        self.mutated_input_indices = mutated_input_indices

    def __repr__(self):
        return f"FunctionalizeCtxWrapper on subgraph {self.subgraph})"

    def __call__(self, *args, **kwargs):
        def append_mutated_inputs(fn):
            if not self.mutated_input_indices:
                return fn

            def wrapped(*args, **kwargs):
                inputs = args[0] if self._boxed_call else args
                # Snapshot before a boxed GraphModule clears its input list.
                mutated_inputs = tuple(inputs[i] for i in self.mutated_input_indices)
                # Dynamo normalizes invoke_subgraph outputs to tuples.
                return (*fn(*args, **kwargs), *mutated_inputs)

            return wrapped

        if isinstance(self.subgraph, torch.fx.GraphModule):
            if self._boxed_call:
                # Not all callers respect _boxed_call (e.g. reenter_make_fx).
                functionalized = self.ctx.functionalize(
                    append_mutated_inputs(self.subgraph)
                )
                if len(args) == 1 and isinstance(args[0], list):
                    return functionalized(args[0])
                return functionalized(list(args))
            else:
                # Running graph with interpreter is needed for propagating the stack_trace
                with fx_traceback.preserve_node_meta():
                    return self.ctx.functionalize(
                        append_mutated_inputs(torch.fx.Interpreter(self.subgraph).run)
                    )(*args, **kwargs)
        functionalized = self.ctx.functionalize(append_mutated_inputs(self.subgraph))
        if self._boxed_call:
            if len(args) == 1 and isinstance(args[0], list):
                return functionalized(args[0])
            return functionalized(list(args))
        return functionalized(*args, **kwargs)


# A wrapper over HigherOrderOperator that also carries its schema
class HopInstance:
    def __init__(self, op: HigherOrderOperator, schema: HopSchema):
        if not isinstance(op, HigherOrderOperator):
            raise AssertionError(f"Expected HigherOrderOperator, got {type(op)}")
        self._op = op
        # Using "_" to be consistent with how we access _schema of OpOverload
        self._schema = schema

    def __call__(self, *args, **kwargs):
        return self._op(*args, **kwargs)

    @staticmethod
    def create(hop: HigherOrderOperator, *args, **kwargs):
        return HopInstance(hop, hop.gen_schema(*args, **kwargs))


# This call_op can be used to call a HopInstance with
# flat args and kwargs. We need to make use of the hop's schema's tree_spec
# to unflatten the args and kwargs before calling the hop.
def call_op(op: OpOverload | HopInstance, args, kwargs):
    if isinstance(op, OpOverload):
        return op(*args, **kwargs)

    if not isinstance(op, HopInstance):
        raise AssertionError(f"Expected HopInstance, got {type(op)}")
    schema = op._schema
    bound_args = list(args)
    bound_kwargs = {}
    for arg in schema.arguments[len(bound_args) :]:
        if arg.name not in kwargs:
            raise AssertionError(f"arg {arg.name} not in kwargs: {kwargs}")
        val = kwargs[arg.name]
        if not arg.kwarg_only:
            bound_args.append(val)
        else:
            bound_kwargs[arg.name] = val

    if schema.tree_spec is not None:
        if len(bound_args) != len(schema.arguments) or len(bound_kwargs) != 0:
            raise AssertionError(
                f"Expected {len(schema.arguments)} bound_args and 0 bound_kwargs, "
                f"got {len(bound_args)} and {len(bound_kwargs)}"
            )
        args, kwargs = pytree.tree_unflatten(bound_args, schema.tree_spec)
        return op(*args, **kwargs)
    else:
        if len(bound_args) + len(bound_kwargs) != len(schema.arguments):
            raise AssertionError(
                f"Expected {len(schema.arguments)} total args, "
                f"got {len(bound_args)} + {len(bound_kwargs)}"
            )
        return op(*bound_args, **bound_kwargs)


def materialize_as_graph(
    fn: Callable,
    args: tuple[Any, ...],
    include_key_set: torch._C.DispatchKeySet | None = None,
    exclude_key_set: torch._C.DispatchKeySet | None = None,
    force_enable_grad=False,
    subgraph_decomp_table: Mapping[OpOverload, Callable] | None = None,
) -> torch.fx.GraphModule:
    if include_key_set is None:
        include_key_set = torch._C._dispatch_tls_local_include_set()
    if exclude_key_set is None:
        exclude_key_set = torch._C._dispatch_tls_local_exclude_set()

    @torch._dynamo.disable(recursive=True, reason=None)
    def _materialize_as_graph_inner():
        from torch._guards import active_fake_mode
        from torch.fx.experimental.proxy_tensor import _CURRENT_MAKE_FX_TRACER

        with suspend_functionalization(), disable_functional_mode():
            fake_mode = None
            if _CURRENT_MAKE_FX_TRACER is not None:
                fake_mode = _CURRENT_MAKE_FX_TRACER.fake_tensor_mode
            if fake_mode is None:
                fake_mode = active_fake_mode()

            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    torch.utils._python_dispatch._disable_current_modes()
                )
                if fake_mode is not None:
                    stack.enter_context(fake_mode)

                with disable_proxy_modes_tracing():
                    unfunc_t = [_from_fun(arg) for arg in args]

                stack.enter_context(
                    torch._C._ForceDispatchKeyGuard(include_key_set, exclude_key_set),
                )
                if force_enable_grad:
                    stack.enter_context(torch.enable_grad())
                return _maybe_reenter_make_fx(
                    fn, subgraph_decomp_table=subgraph_decomp_table
                )(*unfunc_t)

    gm = _materialize_as_graph_inner()
    if gm is None:
        raise AssertionError("materialize_as_graph returned None")
    return gm


def materialize_callable_in_args(op: HopInstance, args, kwargs):
    schema = op._schema
    hop = op._op
    flat_args, flat_spec = pytree.tree_flatten((args, kwargs))

    def wrapped_fn(*flat_args):
        return call_op(op, args, kwargs)

    # We need to trace the higher order op in order to materilaize the callable inputs that
    # are a callable (e.g. after functionalization key)
    gm = reenter_make_fx(wrapped_fn)(*flat_args)
    hop_node = gm.graph.find_nodes(op="call_function", target=hop)[0]
    arg_proxies = pytree.tree_leaves((hop_node.args, hop_node.kwargs))
    if not isinstance(schema, torch._C.FunctionSchema) or len(arg_proxies) != len(
        schema.arguments
    ):
        raise AssertionError(
            f"Expected FunctionSchema with {len(arg_proxies)} arguments"
        )

    # call_op preserves ordering of proxies via schema
    materialized_args = []
    for i, proxy in enumerate(arg_proxies):
        if (
            isinstance(proxy, torch.fx.Node)
            and proxy.op == "get_attr"
            and isinstance(getattr(gm, proxy.target), torch.fx.GraphModule)  # type: ignore[arg-type]
        ):
            if not callable(flat_args[i]):
                raise AssertionError(
                    f"Expected flat_args[{i}] to be callable for {schema}"
                )
            materialized_args.append(getattr(gm, proxy.target))  # type: ignore[arg-type]
        else:
            materialized_args.append(flat_args[i])

    return pytree.tree_unflatten(materialized_args, flat_spec)


def has_user_subclass(args, allowed_subclasses):
    """Check if any tensor arguments are user subclasses.

    This is used to determine if tensor subclasses should get a chance to run
    their own implementation first before falling back to the default implementation.

    Args:
        args: Arguments to check (will be flattened with pytree)
        allowed_subclasses: Tuple of allowed subclass types

    Returns:
        True if user tensor subclasses are found, False otherwise
    """
    flat_args, _ = pytree.tree_flatten(args)

    val = any(
        isinstance(a, torch.Tensor)
        and type(a) is not torch.Tensor
        and not isinstance(a, allowed_subclasses)
        for a in flat_args
    )
    return val


def _has_gen_schema(op: HigherOrderOperator):
    # There is an InvokeQuant argument we cannot gen_schema.
    if op is torch.ops.higher_order.invoke_quant_packed:
        return False
    method = "gen_schema"
    return hasattr(type(op), method) and getattr(type(op), method) is not getattr(
        HigherOrderOperator, method
    )


def filter_with_masks(data: list[torch.Tensor | None], masks: list[bool]):
    if len(data) != len(masks):
        raise AssertionError(
            f"data length ({len(data)}) != masks length ({len(masks)})"
        )
    return [item for item, keep in zip(data, masks) if keep]


def fill_none_with_masks(data: list[torch.Tensor | None], masks: list[bool]):
    data_iter = iter(data)
    return [next(data_iter) if kept else None for kept in masks]


def create_fn_remove_none(
    fn: Callable[_P, Any],
) -> tuple[Callable[_P, list[torch.Tensor]], list[bool]]:
    """Wrap ``fn`` so its non-Tensor output leaves are dropped, and expose the
    mask of which leaves survived.

    Returns ``(wrapped, mask)``:
      - ``wrapped(*args)`` calls ``fn(*args)``, flattens the pytree result and
        returns only its Tensor leaves as a list.
      - ``mask`` is a list populated whenever ``wrapped`` runs -- one bool per
        leaf, ``True`` where the leaf is a Tensor. Callers should read it
        AFTER invoking ``wrapped`` (typically indirectly via
        ``materialize_as_graph``), then pass it to ``fill_none_with_masks``
        to reconstruct the full output with ``None`` at the dropped slots.

    Used in HOP autograd impls in two places:
      - Around a forward branch that may return non-Tensor leaves (None,
        int/SymInt), so ``create_bw_fn``'s joint sees a tensor-only signature.
      - Around the resulting backward joint whose grad list contains ``None``
        at non-differentiable input slots, so the materialized ``GraphModule``
        returns a uniform Tensor list.
    """
    mask: list[bool] = []

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        leaves = pytree.tree_leaves(fn(*args, **kwargs))
        mask.clear()
        mask.extend(isinstance(o, torch.Tensor) for o in leaves)
        return filter_with_masks(leaves, mask)

    return wrapped, mask
