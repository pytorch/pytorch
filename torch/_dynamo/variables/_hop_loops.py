"""Dynamo's variables for higher-order operators that run a body repeatedly."""

import functools
import itertools
from collections.abc import Iterable, Sequence
from typing import Any, cast, TYPE_CHECKING, Union

import torch
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.fx.proxy import Proxy
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree

from .. import graph_break_hints, variables
from ..exc import unimplemented
from ..utils import _make_inlined, get_fake_value, unpack_iterable
from ._hop_branches import _merge_graph_inputs
from .base import VariableTracker
from .higher_order_ops import (
    _call_function_and_unflatten_output,
    _check_supported_callable_arg,
    discard_graph_changes,
    get_tensor_storages,
    make_attr,
    OutputSpec,
    speculate_subgraph,
    TorchHigherOrderOperatorVariable,
    validate_subgraph_output_types,
)
from .lazy import LazyVariableTracker
from .lists import ListVariable
from .tensor import SymNodeVariable, TensorVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def check_meta_consistency_vt(
    vars1: list[VariableTracker],
    vars2: list[VariableTracker],
    lhs_name: str,
    rhs_name: str,
    include_contiguity: bool = True,
) -> None:
    from torch._higher_order_ops.utils import check_meta_consistency

    def _unwrap_var(var: VariableTracker) -> Any:
        if var.is_tensor():
            # pyrefly: ignore[missing-attribute]
            return var.proxy.node.meta["example_value"]
        elif isinstance(var, SymNodeVariable):
            return var.sym_num
        elif var.is_python_constant():
            return var.as_python_constant()
        else:
            unimplemented(
                gb_type="cannot unwrap variable for check_meta_consistency",
                context=str(var),
                explanation=f"Expected {var} to be TensorVariable, SymNodeVariable, or ConstantVariable",
                hints=[],
            )

    unwrapped1 = [_unwrap_var(var) for var in vars1]
    unwrapped2 = [_unwrap_var(var) for var in vars2]

    return check_meta_consistency(
        unwrapped1,
        unwrapped2,
        lhs_name,
        rhs_name,
        include_contiguity=include_contiguity,
    )


def subgraph_mutated_input_storages(
    subgraph: torch.fx.Graph, mutated_input_indices: Iterable[int]
) -> set[StorageWeakRef]:
    """Map subgraph placeholder indices flagged as mutated to their tensor storages.

    Used by HigherOrderVariable subclasses to translate
    ``_dynamo_mutated_input_indices`` into a parent-side storage set,
    which is then matched against the parent's full input list to recover
    the parent-side mutated index list passed as a HOP kwarg.
    """
    placeholders = [node for node in subgraph.nodes if node.op == "placeholder"]
    storages: set[StorageWeakRef] = set()
    for idx in mutated_input_indices:
        if idx >= len(placeholders):
            raise AssertionError(
                f"mutated input index {idx} out of range for {len(placeholders)} placeholders"
            )
        placeholder = placeholders[idx]
        example_value = placeholder.meta.get(
            "example_value", placeholder.meta.get("val", None)
        )
        if not isinstance(example_value, torch.Tensor):
            raise AssertionError("The mutated input must be a tensor")
        storages |= get_tensor_storages(example_value)
    return storages


def parent_mutated_input_indices(
    parent_inputs: Sequence["VariableTracker | Proxy"],
    mutated_input_storages: set[StorageWeakRef],
) -> list[int]:
    """Walk a HOP's full parent-side input list and return the indices whose
    tensor storage matches one of the storages mutated inside any of the
    subgraphs.

    If no subgraph mutation was detected, returns the empty list without
    inspecting any storages. Some inputs (e.g. BatchedTensor under vmap)
    deliberately refuse storage access; we must not trip on those when
    there's nothing to match against.
    """
    if not mutated_input_storages:
        return []
    mutated: list[int] = []
    for idx, inp in enumerate(parent_inputs):
        example_value = None
        if isinstance(inp, VariableTracker):
            if inp.is_tensor():
                example_value = inp.as_proxy().node.meta.get("example_value", None)
        else:
            if not isinstance(inp, Proxy):
                raise AssertionError("Expected inp to be a Proxy")
            example_value = inp.node.meta.get("example_value", inp.node.meta.get("val"))

        if isinstance(example_value, torch.Tensor):
            for storage in get_tensor_storages(example_value):
                if storage in mutated_input_storages:
                    mutated.append(idx)
                    break
    return mutated


def _check_all_tensorvariable(args: list[VariableTracker]) -> None:
    if not all(type(a.realize()) is TensorVariable for a in args):
        unimplemented(
            gb_type="HOP: non torch.Tensor leaf",
            context=f"args types: {[type(a.realize()) for a in args]}",
            explanation="Expected all leaves to be of torch.Tensor type.",
            hints=[],
        )


def _flatten_combine_graph_outputs(combine_graph: torch.fx.Graph) -> None:
    # Ensure that the output of scan is a flattened list of elements,
    # because downstream operations assume that the output of HOPs
    # is flattened
    output_node = combine_graph.find_nodes(op="output")[0]
    output_node.args = (pytree.tree_leaves(output_node.args),)
    combine_graph.lint()


def _unpack_while_loop_args(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> tuple[
    VariableTracker,
    VariableTracker,
    VariableTracker,
    list[VariableTracker],
    list[VariableTracker],
]:
    """Check the arguments and unpack operands and additional_inputs."""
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

    return cond_fn, body_fn, operands, operands_seq, additional_inputs_seq


def _speculate_while_loop_fn(
    self: Union[
        "WhileLoopHigherOrderVariable", "WhileLoopStackOutputHigherOrderVariable"
    ],
    tx: "InstructionTranslatorBase",
    fn: VariableTracker,
    sub_args: list[VariableTracker],
    hop_name: str,
    should_flatten_outputs: bool,
) -> tuple[tuple[VariableTracker, OutputSpec], torch.fx.Graph, dict[Proxy, Proxy]]:
    return speculate_subgraph(
        tx,
        fn,
        sub_args,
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
        should_flatten_outputs=should_flatten_outputs,
        supports_input_mutation=self.supports_input_mutation,
        supports_aliasing=self.supports_aliasing,
        remove_consts_from_outputs=False,
    )


def _check_while_loop_cond_output(cond_r: VariableTracker) -> bool:
    """Check the output of cond_fn; return True if it is a constant false value."""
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
            return True
    return False


def _while_loop_lifted_inputs(
    cond_graph: torch.fx.Graph,
    body_graph: torch.fx.Graph,
    cond_lifted_freevars: dict[Proxy, Proxy],
    body_lifted_freevars: dict[Proxy, Proxy],
    operands_seq: list[VariableTracker],
    additional_inputs_seq: list[VariableTracker],
    mutated_input_storages: set[StorageWeakRef],
) -> tuple[list[Proxy], str]:
    """Merge the inputs lifted by cond_fn and body_fn; return them and mutated_arg_indices."""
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
    return additional_lifted_inputs, mutated_arg_indices


def _install_while_loop_subgraphs(
    tx: "InstructionTranslatorBase",
    cond_graph: torch.fx.Graph,
    cond_nn_modules: dict[str, Any],
    body_graph: torch.fx.Graph,
) -> tuple[Proxy, Proxy]:
    body_nn_modules = dict(tx.output.nn_modules)

    cond_gm = torch.fx.GraphModule(cond_nn_modules, cond_graph)
    body_gm = torch.fx.GraphModule(body_nn_modules, body_graph)
    cond_name = tx.output.install_subgraph("cond_fn", cond_gm)
    body_name = tx.output.install_subgraph("body_fn", body_gm)

    return make_attr(tx, cond_name), make_attr(tx, body_name)


def _unspecialized_carries(
    tx: "InstructionTranslatorBase", operands_seq: list[VariableTracker]
) -> list[VariableTracker]:
    """Return a fresh copy of the carried inputs for one subgraph."""
    from torch._higher_order_ops.while_loop import _create_unbacked_symint
    from torch._subclasses.fake_tensor import maybe_clear_fake_constant

    # Note: this must be run under discard graph changes.
    def unspecialize_carried_inputs(
        tx: "InstructionTranslatorBase", carry: VariableTracker
    ) -> VariableTracker:
        # See NOTE [unspecialize int carry with unbacked symints]
        if (
            carry.is_python_constant() and isinstance(carry.as_python_constant(), int)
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

    return [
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
    args, kwargs = LazyVariableTracker.realize_all((args, kwargs))
    cond_fn, body_fn, operands, operands_seq, additional_inputs_seq = (
        _unpack_while_loop_args(tx, args, kwargs)
    )

    with discard_graph_changes(tx):
        # clone inputs across subgraphs, to avoid unbacked memoization in fake prop
        cond_operands_seq = _unspecialized_carries(tx, operands_seq)
        body_operands_seq = _unspecialized_carries(tx, operands_seq)

    # create cond subgrpahs
    (cond_r, _cond_treespec), cond_graph, cond_lifted_freevars = (
        _speculate_while_loop_fn(
            self,
            tx,
            cond_fn,
            cond_operands_seq + additional_inputs_seq,
            hop_name,
            should_flatten_outputs=False,
        )
    )
    cond_nn_modules = dict(tx.output.nn_modules)
    if _check_while_loop_cond_output(cond_r):
        return operands

    # create body subgraph
    (body_r, body_treespec), body_graph, body_lifted_freevars = (
        _speculate_while_loop_fn(
            self,
            tx,
            body_fn,
            body_operands_seq + additional_inputs_seq,
            hop_name,
            should_flatten_outputs=True,
        )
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

    additional_lifted_inputs, mutated_arg_indices = _while_loop_lifted_inputs(
        cond_graph,
        body_graph,
        cond_lifted_freevars,
        body_lifted_freevars,
        operands_seq,
        additional_inputs_seq,
        mutated_input_storages,
    )

    cond_node, body_node = _install_while_loop_subgraphs(
        tx, cond_graph, cond_nn_modules, body_graph
    )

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
        unpacked_xs, unpacked_args = self._unpack_args(tx, args, kwargs)
        (body_r, body_spec), body_graph, body_lifted_freevars = self._speculate_body(
            tx, args[0], unpacked_xs, unpacked_args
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

        self._check_mutations(body_mutated_inputs, len(unpacked_xs), len(unpacked_args))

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

    @staticmethod
    def _unpack_args(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> tuple[list[VariableTracker], list[VariableTracker]]:
        """Check the arguments (f, xs, args) and return the leaves of xs and args."""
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
        return unpacked_xs, unpacked_args

    def _speculate_body(
        self,
        tx: "InstructionTranslatorBase",
        map_fn: VariableTracker,
        unpacked_xs: list[VariableTracker],
        unpacked_args: list[VariableTracker],
    ) -> tuple[tuple[VariableTracker, OutputSpec], torch.fx.Graph, dict[Proxy, Proxy]]:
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
        return speculate_subgraph(
            tx,
            map_fn,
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

    @staticmethod
    def _check_mutations(body_mutated_inputs: set[int], n_xs: int, n_pos: int) -> None:
        # Mutation handling: map allows in-place writes only to xs
        # (each iteration sees a storage-disjoint slice). Mutations of
        # pos_args or captured freevars are unsafe (see MapImpl.gen_schema
        # for the contract). Placeholder order is [xs, pos_args, freevars].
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


class ScanHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.ops.higher_order.scan"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch._higher_order_ops.scan import (
            _extract_carry_and_out,
            _fresh_unbacked_symbols_since,
            _maybe_bump_epoch_for_leaked_memos,
        )
        from torch._higher_order_ops.utils import first_slice_copy
        from torch.fx.experimental.proxy_tensor import _unwrap_functorch

        self.supports_input_mutation = not torch.is_grad_enabled()

        args, kwargs = LazyVariableTracker.realize_all((args, kwargs))

        def arg_extractor(
            combine_fn: VariableTracker,
            init: VariableTracker,
            xs: VariableTracker,
            additional_inputs: VariableTracker,
        ) -> tuple[VariableTracker, VariableTracker, VariableTracker, VariableTracker]:
            return combine_fn, init, xs, additional_inputs

        combine_fn, init, xs, additional_inputs = arg_extractor(*args, **kwargs)
        init_vars = unpack_iterable(tx, init)
        xs_vars = unpack_iterable(tx, xs)
        additional_inputs_vars = unpack_iterable(tx, additional_inputs)

        combine_fn_is_normalized = self._check_args(
            tx, combine_fn, init, xs, additional_inputs, init_vars
        )
        _check_all_tensorvariable(init_vars)
        _check_all_tensorvariable(xs_vars)
        _check_all_tensorvariable(additional_inputs_vars)

        from torch._subclasses.fake_tensor import maybe_clear_fake_constant

        with discard_graph_changes(tx):
            sub_args_init = [
                ini.call_method(tx, "clone", args=[], kwargs={}) for ini in init_vars
            ]
            # The sub_args_inp is a slice of original input, e.g. if input.size is (3, 4), and scan dim=0
            # the sub_args_inp shape will be (4, ).
            sub_args_inp = [_make_inlined(tx, first_slice_copy)(inp) for inp in xs_vars]
            # See NOTE [unspecialize constant tensor carry]: init and xs slices
            # vary across scan iterations, so clear fake constants before tracing.
            for sub_arg in (*sub_args_init, *sub_args_inp):
                val = sub_arg.as_proxy().node.meta["example_value"]
                if isinstance(val, torch.Tensor):
                    maybe_clear_fake_constant(_unwrap_functorch(val))
            sub_args_additional_inputs = [
                t.call_method(tx, "clone", args=[], kwargs={})
                for t in additional_inputs_vars
            ]

        sub_args = sub_args_init + sub_args_inp + sub_args_additional_inputs
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")
        if tx.fake_mode is None:
            raise AssertionError("tx.fake_mode must not be None")
        before_len = len(tx.output.shape_env.name_to_symbol)
        (
            (combine_result, _combine_spec),
            combine_graph,
            combine_lifted_freevars,
        ) = speculate_subgraph(
            tx,
            combine_fn,
            sub_args,
            sub_kwargs={},
            description=self._HOP_NAME,
            source_target=self.value,
            set_subgraph_inputs="flatten_manual",
            supports_input_mutation=self.supports_input_mutation,
            supports_aliasing=self.supports_aliasing,
            supports_input_input_aliasing=True,
        )
        fresh_symbols = _fresh_unbacked_symbols_since(tx.output.shape_env, before_len)
        _maybe_bump_epoch_for_leaked_memos(
            tx.fake_mode,
            [p.node.meta.get("example_value") for p in combine_lifted_freevars],
            fresh_symbols,
        )

        combine_mutated_inputs = set(
            getattr(combine_graph, "_dynamo_mutated_input_indices", ())
        )

        _flatten_combine_graph_outputs(combine_graph)
        combine_freevars_proxy = list(combine_lifted_freevars.keys())
        combine_result_vars = unpack_iterable(tx, combine_result)

        if combine_fn_is_normalized:
            carry_vars, out_vars = _extract_carry_and_out(
                combine_result_vars, len(init_vars)
            )
        else:
            carry_vars, out_vars, _combine_spec = self._split_combine_fn_result(
                tx, combine_result, combine_result_vars, init_vars
            )

        # Check meta data of carries and inits. If we pass this stage, we are sure that the init and carries
        # have the same tree structure.
        # We set include contiguity=False because we have vmap x HOP tests, where if
        # include_contiguity=True will call t.is_contiguous inside of vmap and get an error
        # "querying is_contiguous inside of vmap for memory_format other than
        # torch.contiguous_format is not yet implemented". This is okay because stride
        # is still checked.
        check_meta_consistency_vt(
            init_vars,
            carry_vars,
            "init",
            "carry",
            include_contiguity=False,
        )

        if fresh_symbols:
            from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

            escaping_targets: list[Any] = []
            for v in carry_vars:
                if isinstance(v, SymNodeVariable):
                    escaping_targets.append(v.sym_num)
                elif v.is_tensor():
                    val = v.as_proxy().node.meta.get("example_value")
                    escaping_targets.append(
                        _unwrap_functorch(val) if isinstance(val, torch.Tensor) else val
                    )
            for v in out_vars:
                if isinstance(v, SymNodeVariable):
                    escaping_targets.append(v.sym_num)
                elif v.is_tensor():
                    val = v.as_proxy().node.meta.get("example_value")
                    if isinstance(val, torch.Tensor):
                        escaping_targets.append(_unwrap_functorch(val).size())
            if leaked := sorted(
                free_unbacked_symbols(escaping_targets) & fresh_symbols, key=str
            ):
                unimplemented(
                    gb_type="torch.scan: unbacked symbol escapes combine_fn output",
                    context=str(leaked),
                    explanation=(
                        f"Unbacked symints {leaked} created inside "
                        "scan combine_fn cannot escape into carry or output metadata."
                    ),
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )

        xs_proxy = xs.as_proxy()
        init_proxy = init.as_proxy()
        additional_inputs_proxy = list(additional_inputs.as_proxy()) + list(
            combine_freevars_proxy
        )

        mutated_arg_indices = self._mutated_arg_indices(
            combine_graph,
            combine_mutated_inputs,
            init_vars,
            xs_vars,
            additional_inputs_vars,
            combine_freevars_proxy,
        )

        combine_gm = torch.fx.GraphModule(dict(tx.output.nn_modules), combine_graph)
        combine_fn_name = tx.output.install_subgraph("scan_combine_fn", combine_gm)

        p_args = (
            make_attr(tx, combine_fn_name),
            init_proxy,
            xs_proxy,
            additional_inputs_proxy,
        )
        hop_kwargs = (
            {"mutated_arg_indices": mutated_arg_indices} if mutated_arg_indices else {}
        )

        return _call_function_and_unflatten_output(
            tx,
            torch.ops.higher_order.scan,
            p_args,
            hop_kwargs,
            None,
            _combine_spec,
            None,
        )

    @staticmethod
    def _check_combine_fn_is_normalized(combine_fn_var: VariableTracker) -> bool:
        """Return whether combine_fn is a graph module rather than a functools.partial."""
        if not isinstance(
            combine_fn_var,
            (
                variables.nn_module.NNModuleVariable,
                variables.nn_module.UnspecializedNNModuleVariable,
                variables.FunctoolsPartialVariable,
            ),
        ):
            unimplemented(
                gb_type="torch.scan: improper combine_fn",
                context=str(combine_fn_var),
                explanation="Expected combine_fn to be wrapped as functools.partial in scan user-facing api "
                f"or a graph module if we're re-exporting but got {combine_fn_var.python_type()}.",
                hints=[
                    *graph_break_hints.DIFFICULT,
                ],
            )
        return isinstance(
            combine_fn_var,
            (
                variables.nn_module.NNModuleVariable,
                variables.nn_module.UnspecializedNNModuleVariable,
            ),
        )

    def _check_args(
        self,
        tx: "InstructionTranslatorBase",
        combine_fn: VariableTracker,
        init: VariableTracker,
        xs: VariableTracker,
        additional_inputs: VariableTracker,
        init_vars: list[VariableTracker],
    ) -> bool:
        """Check the inputs and return whether combine_fn is a graph module."""
        # combine_fn input check
        combine_fn_is_normalized = self._check_combine_fn_is_normalized(combine_fn)
        if combine_fn_is_normalized:
            combine_gm = combine_fn.value  # type: ignore[attr-defined]
            if not isinstance(combine_gm, torch.fx.GraphModule):
                raise AssertionError(
                    f"Expected combine_gm to be a GraphModule, got {combine_fn}, {combine_gm}"
                )
        else:
            # combine_fn input check
            # We need to get the pure combine_fn from the functools.partial
            _check_supported_callable_arg(
                tx,
                combine_fn.keywords["combine_fn"],  # type: ignore[attr-defined]
                "combine_fn",
            )
        # xs input check
        if not isinstance(xs, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.scan: improper xs",
                context=str(xs),
                explanation=f"Expected xs to be a list/tuple but got {xs.python_type()}",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )
        # init input check
        if not isinstance(init, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.scan: improper init",
                context=str(init),
                explanation=f"Expected init to be a list/tuple with at least one element but got {init.python_type()}",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )

        if len(init_vars) == 0:
            unimplemented(
                gb_type="torch.scan: no init leaves",
                context="",
                explanation="Expected init leaves.",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )

        # additional_inputs input check
        if not isinstance(additional_inputs, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.scan: improper additional_inputs",
                context=str(additional_inputs),
                explanation=f"Expected additional_inputs to be a list/tuple but got {additional_inputs.python_type()}",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )
        return combine_fn_is_normalized

    @staticmethod
    def _split_combine_fn_result(
        tx: "InstructionTranslatorBase",
        combine_result: VariableTracker,
        combine_result_vars: list[VariableTracker],
        init_vars: list[VariableTracker],
    ) -> tuple[list[VariableTracker], list[VariableTracker], OutputSpec]:
        """Split the (next_carry, y) of a user combine_fn into carry and output leaves."""
        if len(combine_result_vars) != 2:
            unimplemented(
                gb_type="torch.scan: improper combine_fn number of returns",
                context=str(combine_result_vars),
                explanation=f"Expect combine_fn to return a tuple (next_carry, y) but got {combine_result_vars}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
        carry_tree, out_vars = combine_result_vars
        carry_vars, _ = unpack_iterable(
            tx, _make_inlined(tx, pytree.tree_flatten)(carry_tree)
        )
        carry_vars = unpack_iterable(tx, carry_vars)
        out_vars = unpack_iterable(tx, _make_inlined(tx, pytree.tree_leaves)(out_vars))

        # additional output checking
        _combine_spec = OutputSpec(
            _make_inlined(tx, pytree.tree_structure)(combine_result)  # type: ignore[arg-type]
        )

        check_meta_consistency_vt(
            init_vars,
            carry_vars,
            "init",
            "carry",
        )
        return carry_vars, out_vars, _combine_spec

    @staticmethod
    def _mutated_arg_indices(
        combine_graph: torch.fx.Graph,
        combine_mutated_inputs: set[int],
        init_vars: list[VariableTracker],
        xs_vars: list[VariableTracker],
        additional_inputs_vars: list[VariableTracker],
        combine_freevars_proxy: list[Proxy],
    ) -> str:
        # Mutation handling: scan allows in-place writes only to
        # additional_inputs (lifted, loop-invariant tensors). Mutations of
        # init / xs are unsafe (see ScanOp.gen_schema for the contract) so
        # we graph-break here with a precise message. The remaining indices
        # are mapped through the parent-side input list to produce a
        # comma-joined ``mutated_arg_indices`` kwarg for the HOP call,
        # mirroring while_loop.
        n_init = len(init_vars)
        n_xs = len(xs_vars)

        disallowed = sorted(i for i in combine_mutated_inputs if i < n_init + n_xs)
        if disallowed:
            init_part = [i for i in disallowed if i < n_init]
            xs_part = [i - n_init for i in disallowed if n_init <= i]
            unimplemented(
                gb_type="torch.scan: combine_fn mutates init or xs",
                context=f"init={init_part}, xs={xs_part}",
                explanation=(
                    "scan only supports in-place mutation of additional_inputs "
                    "(loop-invariant tensors). init is the *initial* carry only -- "
                    "from step 1 on the driver feeds combine_fn's returned carry, "
                    "so an in-place write to init would only affect step 0. "
                    "xs[t] is a fresh, storage-disjoint slice each step, so a "
                    "mutation cannot be observed by step t+1. Update the carry "
                    "via the combine_fn return value; for in-place lifted buffers "
                    "use additional_inputs."
                ),
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # additional_inputs (subgraph indices [n_init+n_xs, ...)) plus any
        # lifted freevars (indices >= n_init+n_xs+n_additional). Both are
        # carried as additional_inputs at the HOP-call layer.
        all_scan_inputs: list[VariableTracker | Proxy] = (
            list(init_vars)
            + list(xs_vars)
            + list(additional_inputs_vars)
            + list(combine_freevars_proxy)
        )
        # Build a parent-storage set from the subgraph placeholders that were
        # detected as mutated, then re-map through ``all_scan_inputs`` so we
        # cover both regular additional_inputs and lifted freevars.
        mutated_input_storages = subgraph_mutated_input_storages(
            combine_graph,
            {i for i in combine_mutated_inputs if i >= n_init + n_xs},
        )
        mutated_inputs = parent_mutated_input_indices(
            all_scan_inputs, mutated_input_storages
        )
        return ",".join(str(i) for i in mutated_inputs)


class AssociativeScanHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.ops.higher_order.associative_scan"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch._higher_order_ops.utils import first_slice_copy

        args, kwargs = LazyVariableTracker.realize_all((args, kwargs))

        def arg_extractor(
            combine_fn: VariableTracker,
            xs: VariableTracker,
            additional_inputs: VariableTracker,
        ) -> tuple[VariableTracker, VariableTracker, VariableTracker]:
            return combine_fn, xs, additional_inputs

        combine_fn, xs, additional_inputs = arg_extractor(*args, **kwargs)
        xs_treespec, xs_vars, additional_inputs_vars = self._check_args(
            tx, args, combine_fn, xs, additional_inputs
        )

        # Trace the subgraph
        # The sub_args is a slice of original input, e.g. if input.size is (3, 4), and scan dim=0
        # the sub_args shape will be (4, ).
        with discard_graph_changes(tx):
            sub_args = [
                _make_inlined(tx, first_slice_copy)(leaf)
                for leaf in itertools.chain(xs_vars, xs_vars)
            ]
            sub_args_additional_inputs = [
                t.call_method(tx, "clone", args=[], kwargs={})
                for t in additional_inputs_vars
            ]

        sub_args = sub_args + sub_args_additional_inputs
        if self._HOP_NAME is None:
            raise AssertionError("_HOP_NAME must be set")
        (
            (combine_result, _combine_spec),
            combine_graph,
            combine_lifted_freevars,
        ) = speculate_subgraph(
            tx,
            combine_fn,
            sub_args,
            sub_kwargs={},
            description=self._HOP_NAME,
            source_target=self.value,
            set_subgraph_inputs="flatten_manual",
            supports_input_mutation=self.supports_input_mutation,
            supports_aliasing=self.supports_aliasing,
        )

        _flatten_combine_graph_outputs(combine_graph)
        results = self._check_combine_fn_output(tx, combine_result, xs_treespec)

        # We set include contiguity=False because we have vmap x HOP tests, where if
        # include_contiguity=True will call t.is_contiguous inside of vmap and get an error
        # "querying is_contiguous inside of vmap for memory_format other than
        # torch.contiguous_format is not yet implemented". This is okay because stride
        # is still checked.
        check_meta_consistency_vt(
            [_make_inlined(tx, first_slice_copy)(t) for t in xs_vars],
            results.items,  # type: ignore[attr-defined]
            "initial_xs",
            "combine_fn_output",
            include_contiguity=False,
        )

        combine_gm = torch.fx.GraphModule(dict(tx.output.nn_modules), combine_graph)
        self._check_combine_fn_is_pointwise(
            tx, combine_gm, sub_args, combine_lifted_freevars
        )

        combine_fn_name = tx.output.install_subgraph(
            "associative_scan_combine_fn", combine_gm
        )

        # Compute the proxies
        xs_proxy = xs.as_proxy()
        combine_freevars_proxy = tuple(combine_lifted_freevars.keys())
        additional_inputs_proxy = additional_inputs.as_proxy() + combine_freevars_proxy

        p_args = (
            make_attr(tx, combine_fn_name),
            xs_proxy,
            additional_inputs_proxy,
        )

        return _call_function_and_unflatten_output(
            tx,
            torch.ops.higher_order.associative_scan,
            p_args,
            {},
            None,
            OutputSpec(xs_treespec),  # type: ignore[arg-type]
            None,
        )

    @staticmethod
    def _check_args(
        tx: "InstructionTranslatorBase",
        args: list[Any],
        combine_fn: VariableTracker,
        xs: VariableTracker,
        additional_inputs: VariableTracker,
    ) -> tuple[VariableTracker, list[VariableTracker], list[VariableTracker]]:
        """Return the treespec of xs and the leaves of xs and additional_inputs."""
        if args[0].python_type() is functools.partial:
            # This is the standard case when the user calls the frontend
            # and the frontend invokes dynamo
            if len(args) != 2:
                unimplemented(
                    gb_type="torch.associative_scan: improper args",
                    context=f"args: {args}",
                    explanation=f"torch.associative_scan expects 2 positional arguments (got {len(args)}) "
                    "Usage: associative_scan(combine_fn, xs)",
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )

            xs_treespec = args[0].keywords["spec"]

            # combine_fn input check
            # We need to get the pure combine_fn from the functools.partial
            _check_supported_callable_arg(
                tx,
                combine_fn.keywords["combine_fn"],  # type: ignore[attr-defined]
                "combine_fn",
            )
        else:
            # This case is hit during re-tracing, for example in export tests
            # In this case, the combine_fn is a callable and not a functools.partial
            xs_treespec = _make_inlined(tx, pytree.tree_structure)(xs)

            _check_supported_callable_arg(tx, combine_fn, "combine_fn")

        # xs input check
        if not isinstance(xs, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.associative_scan: improper xs",
                context=str(xs),
                explanation=f"Expected xs to be a list/tuple but got {xs.python_type()}",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )
        xs_vars = unpack_iterable(tx, xs)
        _check_all_tensorvariable(xs_vars)

        # additional_inputs input check
        if not isinstance(additional_inputs, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.associative_scan: improper additional_inputs",
                context=str(additional_inputs),
                explanation=f"Expected additional_inputs to be a list/tuple but got {additional_inputs.python_type()}",
                hints=[
                    *graph_break_hints.DYNAMO_BUG,
                ],
            )
        additional_inputs_vars = unpack_iterable(tx, additional_inputs)
        _check_all_tensorvariable(additional_inputs_vars)
        return xs_treespec, xs_vars, additional_inputs_vars

    @staticmethod
    def _check_combine_fn_output(
        tx: "InstructionTranslatorBase",
        combine_result: VariableTracker,
        xs_treespec: VariableTracker,
    ) -> VariableTracker:
        """Check that combine_fn returns the tree structure of xs; return its leaves."""
        # Collect the results from the combine_fn
        results, _combine_treespec = unpack_iterable(
            tx, _make_inlined(tx, pytree.tree_flatten)(combine_result)
        )

        # Check whether the combine_fn returns one child tree for the output.
        if _combine_treespec.as_python_constant().num_leaves < 1:
            unimplemented(
                gb_type="torch.associative_scan: combine_fn improper number of leaves",
                context=str(_combine_treespec.as_python_constant()),
                explanation="combine_fn needs to produce one pytree for the output "
                f"but combine_fn produces the pytree {_combine_treespec.as_python_constant()}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # Check whether the outs produced by combine_fn has the same treespec as xs
        # We need to have this check this way, because in case init is a TreeSpec and carry
        # but carry is only a LeafSpec, these two cannot be compared correctly.
        if (
            xs_treespec.as_python_constant().is_leaf()
            != _combine_treespec.as_python_constant().is_leaf()
        ) or not _make_inlined(tx, pytree.TreeSpec.__eq__)(
            xs_treespec, _combine_treespec
        ).as_python_constant():
            unimplemented(
                gb_type="torch.associative_scan: mismatched input/output tree structure",
                context=f"xs: {xs_treespec.as_python_constant()}, output: {_combine_treespec.as_python_constant()}",
                explanation="The tree structure of the xs and the outs of the combine_fn are expected to be identical, but got "
                f"xs: {xs_treespec.as_python_constant()} vs output: {_combine_treespec.as_python_constant()}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
        return results

    @staticmethod
    def _check_combine_fn_is_pointwise(
        tx: "InstructionTranslatorBase",
        combine_gm: torch.fx.GraphModule,
        sub_args: list[VariableTracker],
        combine_lifted_freevars: dict[Proxy, Proxy],
    ) -> None:
        """Trace combine_gm on fake inputs and raise if a node has a use that is not pointwise."""
        combine_freevars_proxy = tuple(combine_lifted_freevars.keys())

        # Compute the proxies for the input check
        proxy_vars_inputcheck = (
            tuple(sarg.as_proxy() for sarg in sub_args) + combine_freevars_proxy
        )

        from torch._higher_order_ops.utils import _maybe_fake_tracing
        from torch._inductor.utils import is_pointwise_use

        if tx.fake_mode is None:
            raise AssertionError("tx.fake_mode must not be None")
        with tx.fake_mode:
            sub_args_fake = [
                (
                    leaf.node.meta["example_value"].clone()
                    if hasattr(leaf.node.meta["example_value"], "clone")
                    else leaf.node.meta["example_value"]
                )
                for leaf in pytree.tree_leaves(proxy_vars_inputcheck)
            ]
            pre_dispatch = False

            fx = _maybe_fake_tracing(
                combine_gm, sub_args_fake, pre_dispatch=pre_dispatch
            )

            for node in fx.graph.nodes:
                # Check that the combine_fn is pointwise, if combine_mode='pointwise'
                if not all(
                    is_pointwise_use(use) or use.op == "output" for use in node.users
                ):
                    raise RuntimeError(
                        "For combine_mode='pointwise', the combine_fn needs to be pointwise"
                    )
