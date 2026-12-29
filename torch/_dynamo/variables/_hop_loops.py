"""Dynamo's variables for higher-order operators that run a body repeatedly."""

from typing import cast, TYPE_CHECKING, Union

import torch
from torch.fx.passes.shape_prop import _extract_tensor_metadata

from .. import graph_break_hints
from ..exc import unimplemented
from ..utils import get_fake_value, unpack_iterable
from .base import VariableTracker
from .higher_order_ops import (
    _call_function_and_unflatten_output,
    _check_all_tensorvariable,
    _check_supported_callable_arg,
    _merge_graph_inputs,
    check_meta_consistency_vt,
    discard_graph_changes,
    make_attr,
    parent_mutated_input_indices,
    speculate_subgraph,
    subgraph_mutated_input_storages,
    TorchHigherOrderOperatorVariable,
    validate_subgraph_output_types,
)
from .lazy import LazyVariableTracker
from .lists import ListVariable
from .tensor import SymNodeVariable, TensorVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch.fx.proxy import Proxy


def _call_while_loop(
    self: Union[
        "WhileLoopHigherOrderVariable", "WhileLoopStackOutputHigherOrderVariable"
    ],
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
    stack_output: bool,
    hop_name: str,
) -> VariableTracker:
    from torch._higher_order_ops.while_loop import _create_unbacked_symint
    from torch._subclasses.fake_tensor import maybe_clear_fake_constant

    args, kwargs = LazyVariableTracker.realize_all((args, kwargs))
    cond_fn, body_fn, operands, additional_inputs = args

    # Input checks
    for i, k in enumerate(["cond_fn", "body_fn", "operands"]):
        if v := kwargs.pop(k, None):
            if i != len(args):
                raise AssertionError(
                    "did not provide the right number of non-keyword args"
                )
            args.append(v)

    if kwargs or len(args) != 4:
        unimplemented(
            gb_type="torch.while_loop: improper args/kwargs",
            context=f"args: {args}, kwargs: {kwargs}",
            explanation=f"torch.while_loop expects 4 positional arguments (got {len(args)}) "
            f"and no keyword arguments (got {len(kwargs)}) "
            "Usage: while_loop(cond_fn, body_fn, operands)",
            hints=[
                *graph_break_hints.USER_ERROR,
            ],
        )

    # cond_fn and body_fn input check
    _check_supported_callable_arg(tx, cond_fn, "cond_fn")
    _check_supported_callable_arg(tx, body_fn, "body_fn")

    # operands input check
    operands_seq = unpack_iterable(tx, operands)

    # additional_inputs input check
    if not isinstance(additional_inputs, (ListVariable, TupleVariable)):
        unimplemented(
            gb_type="torch.while_loop: improper additional_inputs",
            context=str(additional_inputs),
            explanation=f"Expected additional_inputs to be a list/tuple but got {additional_inputs.python_type()}",
            hints=[
                *graph_break_hints.DYNAMO_BUG,
            ],
        )
    additional_inputs_seq = unpack_iterable(tx, additional_inputs)

    with discard_graph_changes(tx):
        # Note: this must be run under discard graph changes.
        def unspecialize_carried_inputs(
            tx: "InstructionTranslatorBase", carry: VariableTracker
        ) -> VariableTracker:
            # See NOTE [unspecialize int carry with unbacked symints]
            if (
                carry.is_python_constant()
                and isinstance(carry.as_python_constant(), int)
            ) or isinstance(carry, SymNodeVariable):
                example_value = _create_unbacked_symint(
                    tx.output.fake_mode, ignore_fresh_unbacked_symbols=True
                )
                proxy = tx.output.current_tracer.create_graph_input(
                    "unbacked_symint", type(example_value), example_value
                )
                return SymNodeVariable.create(tx, proxy, example_value)
            else:
                # See NOTE [unspecialize constant tensor carry]
                if not carry.is_tensor():
                    raise AssertionError("Expected carry to be a tensor")
                cloned_carry = cast(TensorVariable, carry.clone())
                maybe_clear_fake_constant(cloned_carry.proxy.node.meta["example_value"])
                return cloned_carry

        # clone inputs across subgraphs, to avoid unbacked memoization in fake prop
        cond_operands_seq = [
            unspecialize_carried_inputs(
                tx,
                (
                    carry.call_method(tx, "clone", args=[], kwargs={})
                    if carry.is_tensor()
                    else carry
                ),
            )
            for carry in operands_seq
        ]
        body_operands_seq = [
            unspecialize_carried_inputs(
                tx,
                (
                    carry.call_method(tx, "clone", args=[], kwargs={})
                    if carry.is_tensor()
                    else carry
                ),
            )
            for carry in operands_seq
        ]

    # create cond subgrpahs
    (
        (cond_r, _cond_treespec),
        cond_graph,
        cond_lifted_freevars,
    ) = speculate_subgraph(
        tx,
        cond_fn,
        cond_operands_seq + additional_inputs_seq,
        {},
        hop_name,
        source_target=self.value,
        # NOTE [why we cannot use "automatic" for while_loop]:
        # The reason is that we want to enforce
        # the ordering of inputs and outputs to be consistent and the ordering
        # of cond_fn and body_fn to the consistent.
        # e.g. suppose we use "automatic" and we have:
        #
        # def body_fn(ph1, ph2):
        #   new_a, new_b = ph2.cos(), ph1.sin()
        #   return new_a, new_b
        #
        # a, b = torch.randn(3), torch.randn(3)
        # new_a, new_b = body_fn(a, b)
        #
        # Using automatic, the ordering of arguments will be the order that they're
        # used. In this example, the capture graph looks like:
        #
        # def captured_body(ph1, ph2):
        #   new_a, new_b = ph1.cos(), ph2.add_(1)
        #   return new_a, new_b
        #
        # This is fine when we change the calling convention of captured_body to be
        # new_a, new_b = captured_body(b, a).
        # But for while_loop, the next iteration's input is previous iteration output
        # we'll end up feeding captured_body(new_a, new_b) instead.
        # So it's best we always enforce the ordering of carried_inputs the same as outputs
        # with "flatten_manual".
        set_subgraph_inputs="flatten_manual",
        supports_input_mutation=self.supports_input_mutation,
        supports_aliasing=self.supports_aliasing,
        remove_consts_from_outputs=False,
    )
    cond_nn_modules = dict(tx.output.nn_modules)
    validate_subgraph_output_types(cond_r)
    if cond_r.is_tensor():
        cond_r_meta = _extract_tensor_metadata(
            # type: ignore[attr-defined]
            cond_r.proxy.node.meta["example_value"],
            include_contiguity=False,
        )
        if cond_r_meta.dtype != torch.bool or cond_r_meta.shape != torch.Size([]):
            unimplemented(
                gb_type="torch.while_loop: unsupported cond_fn return type",
                context=str(cond_r),
                explanation=f"Expected cond_fn to return a scalar tensor or a bool but got {cond_r_meta.shape}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
    elif cond_r.is_python_constant():
        # short-circuiting while_loop when cond_fn returns a constant such as 0, 1 True or False
        pred = cond_r.as_python_constant()
        if pred:
            unimplemented(
                gb_type="torch.while_loop: infinite loop detected",
                context=str(cond_r),
                explanation=f"Infinite loop detected because while_loop's cond_fn always returns the same value {pred}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
        else:
            return operands

    # create body subgraph
    (
        (body_r, body_treespec),
        body_graph,
        body_lifted_freevars,
    ) = speculate_subgraph(
        tx,
        body_fn,
        body_operands_seq + additional_inputs_seq,
        {},
        hop_name,
        source_target=self.value,
        set_subgraph_inputs="flatten_manual",
        should_flatten_outputs=True,
        supports_input_mutation=self.supports_input_mutation,
        supports_aliasing=self.supports_aliasing,
        remove_consts_from_outputs=False,
    )
    validate_subgraph_output_types(body_r)
    cond_mutated_inputs = set(getattr(cond_graph, "_dynamo_mutated_input_indices", ()))
    body_mutated_inputs = set(getattr(body_graph, "_dynamo_mutated_input_indices", ()))

    mutated_input_storages = subgraph_mutated_input_storages(
        cond_graph, cond_mutated_inputs
    ) | subgraph_mutated_input_storages(body_graph, body_mutated_inputs)

    # We set include contiguity=False because we have vmap x HOP tests, where if
    # include_contiguity=True will call t.is_contiguous inside of vmap and get an error
    # "querying is_contiguous inside of vmap for memory_format other than
    # torch.contiguous_format is not yet implemented". This is okay because stride
    # is still checked.
    check_meta_consistency_vt(
        unpack_iterable(tx, body_r),
        operands_seq,
        "body_fn_output",
        "carried_inputs",
        include_contiguity=False,
    )

    shared, (cond_unique, body_unique) = _merge_graph_inputs(
        [cond_graph, body_graph],
        [cond_lifted_freevars, body_lifted_freevars],
        ["cond_fn", "body_fn"],
    )

    additional_lifted_inputs = shared + cond_unique + body_unique
    all_while_loop_inputs: list[VariableTracker | Proxy] = (
        list(operands_seq)
        + list(additional_inputs_seq)
        + list(additional_lifted_inputs)
    )
    mutated_inputs = parent_mutated_input_indices(
        all_while_loop_inputs, mutated_input_storages
    )

    mutated_arg_indices = ",".join(str(i) for i in mutated_inputs)

    body_nn_modules = dict(tx.output.nn_modules)

    cond_gm = torch.fx.GraphModule(cond_nn_modules, cond_graph)
    body_gm = torch.fx.GraphModule(body_nn_modules, body_graph)
    cond_name = tx.output.install_subgraph("cond_fn", cond_gm)
    body_name = tx.output.install_subgraph("body_fn", body_gm)

    cond_node = make_attr(tx, cond_name)
    body_node = make_attr(tx, body_name)

    operands_proxy = tuple(operand.as_proxy() for operand in operands_seq)
    additional_inputs_proxy = tuple(
        [inp.as_proxy() for inp in additional_inputs_seq] + additional_lifted_inputs
    )
    p_args = (
        cond_node,
        body_node,
        operands_proxy,
        additional_inputs_proxy,
    )
    hop_kwargs = (
        {"mutated_arg_indices": mutated_arg_indices}
        if not stack_output and mutated_arg_indices
        else {}
    )
    return _call_function_and_unflatten_output(
        tx,
        self.value,
        p_args,
        hop_kwargs,
        None,
        body_treespec,
        body_r,
    )


class WhileLoopHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.while_loop"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")
        self.supports_input_mutation = not torch.is_grad_enabled()
        return _call_while_loop(
            self, tx, args, kwargs, stack_output=False, hop_name=self._HOP_NAME
        )


class WhileLoopStackOutputHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.while_loop"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")
        return _call_while_loop(
            self, tx, args, kwargs, stack_output=True, hop_name=self._HOP_NAME
        )


class MapHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.ops.higher_order.map_impl"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.supports_input_mutation = not torch.is_grad_enabled()

        args, kwargs = LazyVariableTracker.realize_all((args, kwargs))

        if len(kwargs) > 0:
            unimplemented(
                gb_type="torch.map: kwargs not supported",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation=f"torch.map expects no keyword arguments (got {len(kwargs)})",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        _check_supported_callable_arg(tx, args[0], "map_fn")

        # args = f, flat_xs, flat_args
        if not isinstance(args[1], (ListVariable, TupleVariable)):
            raise AssertionError(
                f"Expected args[1] to be a ListVariable or TupleVariable, got {args[1]}"
            )
        if not isinstance(args[2], (ListVariable, TupleVariable)):
            raise AssertionError(
                f"Expected args[2] to be a ListVariable or TupleVariable, got {args[2]}"
            )
        unpacked_xs = unpack_iterable(tx, args[1])
        unpacked_args = unpack_iterable(tx, args[2])

        sample_shape = get_fake_value(unpacked_xs[0].as_proxy().node, tx).size()

        if len(sample_shape) < 1 or sample_shape[0] == 0:
            unimplemented(
                gb_type="torch.map: improper inputs",
                context=str(sample_shape),
                explanation="torch.map doesn't support scalar or non-zero sized tensors during tracing.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # To get the example output from map() we will need to provide at least one sample to
        # the loop body. In our case we will always use xs[0], and our map() won't support zero
        # sized tensor during tracing.
        with discard_graph_changes(tx):
            sliced_xs = [
                xs.call_method(
                    tx,
                    "select",
                    args=[VariableTracker.build(tx, 0), VariableTracker.build(tx, 0)],
                    kwargs={},
                )
                for xs in unpacked_xs
            ]
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")

        # TODO: Support kwargs
        (
            (body_r, body_spec),
            body_graph,
            body_lifted_freevars,
        ) = speculate_subgraph(
            tx,
            args[0],
            [
                *sliced_xs,
                *unpacked_args,
            ],
            {},
            self._HOP_NAME,
            source_target=self.value,
            set_subgraph_inputs="flatten_manual",
            should_flatten_outputs=True,
            # TODO - removing consts from control flow ops need more work
            remove_consts_from_outputs=False,
            supports_input_mutation=self.supports_input_mutation,
            supports_aliasing=self.supports_aliasing,
        )

        body_mutated_inputs = set(
            getattr(body_graph, "_dynamo_mutated_input_indices", ())
        )

        # Check all outputs of map are tensors.
        # For map, outputting None is OK, thus ignore None values in the check
        body_r_vars = unpack_iterable(tx, body_r)
        none_mask = [x.is_constant_none() for x in body_r_vars]
        _check_all_tensorvariable(
            [br for bm, br in zip(none_mask, body_r_vars) if not bm]
        )

        # Mutation handling: map allows in-place writes only to xs
        # (each iteration sees a storage-disjoint slice). Mutations of
        # pos_args or captured freevars are unsafe (see MapImpl.gen_schema
        # for the contract). Placeholder order is [xs, pos_args, freevars].
        n_xs = len(unpacked_xs)
        n_pos = len(unpacked_args)

        pos_args_mutated = sorted(
            i - n_xs for i in body_mutated_inputs if n_xs <= i < n_xs + n_pos
        )
        if pos_args_mutated:
            unimplemented(
                gb_type="torch.map: f mutates pos_args",
                context=f"pos_args={pos_args_mutated}",
                explanation=(
                    "map only supports in-place mutation of xs (each "
                    "iteration sees a storage-disjoint slice). pos_args "
                    "are loop-invariant: every iteration sees the same "
                    "tensor, so a mutation makes iterations depend on each "
                    "other, breaking map's independence contract and "
                    "introducing a data race under any parallel lowering. "
                    "Use scan or while_loop if sequential buffer updates "
                    "are required."
                ),
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        freevars_mutated = sorted(
            i - n_xs - n_pos for i in body_mutated_inputs if i >= n_xs + n_pos
        )
        if freevars_mutated:
            unimplemented(
                gb_type="torch.map: f mutates a captured tensor",
                context=f"freevars={freevars_mutated}",
                explanation=(
                    "map only supports in-place mutation of xs. A tensor "
                    "captured from the enclosing scope (lifted parameter) is loop-invariant: "
                    "every iteration sees the same tensor, so a mutation "
                    "makes iterations depend on each other, breaking map's "
                    "independence contract and introducing a data race "
                    "under any parallel lowering. Pass the buffer through "
                    "xs, or use scan / while_loop if sequential buffer "
                    "updates are required."
                ),
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # No storage round-trip needed: aliasing graph-breaks upstream, so the
        # mutated subgraph placeholder indices are already the parent xs indices.
        mutated_arg_indices = ",".join(str(i) for i in sorted(body_mutated_inputs))

        body_nn_modules = dict(tx.output.nn_modules)

        body_name = tx.output.install_subgraph(
            "map_body",
            torch.fx.GraphModule(body_nn_modules, body_graph),
        )

        body_node = make_attr(tx, body_name)

        p_args = (
            body_node,
            [xs.as_proxy() for xs in unpacked_xs],
            [arg.as_proxy() for arg in unpacked_args]
            + list(body_lifted_freevars.keys()),
        )
        return _call_function_and_unflatten_output(
            tx,
            torch.ops.higher_order.map_impl,
            p_args,
            {"mutated_arg_indices": mutated_arg_indices} if mutated_arg_indices else {},
            None,
            body_spec,
            body_r,
        )
