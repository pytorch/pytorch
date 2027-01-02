"""Dynamo's variables for higher-order operators that pick one of several branches: cond and switch."""

import itertools
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, TYPE_CHECKING

import torch
from torch.fx.graph_module import GraphModule
from torch.fx.proxy import Proxy
from torch.utils import _pytree as pytree

from .. import graph_break_hints
from ..exc import unimplemented
from ..utils import _make_inlined, unpack_iterable
from .base import VariableTracker
from .constant import ConstantVariable
from .higher_order_ops import (
    _call_function_and_unflatten_output,
    _check_supported_callable_arg,
    find_mismatched_vars,
    make_attr,
    OutputSpec,
    speculate_subgraph,
    TorchHigherOrderOperatorVariable,
)
from .lazy import LazyVariableTracker
from .tensor import SymNodeVariable, TensorVariable
from .tuples import TupleVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def only_consist_of(
    var: Any, types: tuple[type, ...], allow_none: bool = False
) -> bool:
    mismatch_vars = find_mismatched_vars(var, types, allow_none=allow_none)
    return len(mismatch_vars) == 0


def _hoist_bool_outputs(
    tx: "InstructionTranslatorBase",
    graphs: Sequence[torch.fx.Graph],
    spec: OutputSpec,
    result: VariableTracker,
) -> VariableTracker:
    """Keep common Python bool leaves out of the tensor and SymInt outputs."""
    from ..external_utils import filter_out_const_values

    # speculate_subgraph flattened the branch results, but kept constants
    # because integer leaves can differ and become SymInts. Only hoist bools
    # that agree in every branch, keeping False distinct from integer zero.
    outputs = [graph.output_node() for graph in graphs]
    leaves = [tuple(pytree.tree_leaves(node.args)) for node in outputs]
    if any(len(row) != len(leaves[0]) for row in leaves[1:]):
        # TreeSpec equality can return NotImplemented. Leave arity errors to the HOP.
        return result

    bools = [[v if type(v) is bool else None for v in row] for row in leaves]
    for i, values in enumerate(bools[1:], 1):
        if values == bools[0]:
            continue
        leaf = next(j for j, (a, b) in enumerate(zip(bools[0], values)) if a != b)
        unimplemented(
            gb_type="HOP: mismatched bool branch outputs",
            context=f"output {leaf}: branch 0 returned {leaves[0][leaf]!r}, branch {i} returned {leaves[i][leaf]!r}",
            explanation="Python bool outputs must match in type and value across branches.",
            hints=[
                "Use the same Python bool in all branches or return a scalar bool tensor for a branch-dependent value.",
                *graph_break_hints.USER_ERROR,
            ],
        )

    mask = [v is not None for v in bools[0]]
    if not any(mask):
        return result

    # Auto-functionalization needs at least one branch output to carry mutations.
    if all(mask) and any(
        getattr(graph, "_dynamo_mutated_input_indices", ()) for graph in graphs
    ):
        unimplemented(
            gb_type="HOP: mutating branches with only bool outputs",
            context=f"All {len(mask)} outputs are Python booleans.",
            explanation="A branch that mutates an input cannot return only Python booleans.",
            hints=[
                "Return the flag as a scalar bool tensor.",
                *graph_break_hints.USER_ERROR,
            ],
        )

    for node, row in zip(outputs, leaves):
        node.args = (filter_out_const_values(row, mask),)
    spec.masks_to_filter_const_values = mask
    spec.const_values = bools[0]
    return _make_inlined(tx, filter_out_const_values)(result, mask)


# N-branch generalization of former _merge_graph_inputs. Used by torch.cond (2 branches)
# and torch.switch (N branches): both must produce subgraphs with a unified
# placeholder signature so the higher order op can pass a single operand list.
#
# Returns (shared, unique_per_branch):
#   * shared: proxies present in every branch's lifted freevars. For plain
#     proxies, "present" means by identity. For get_attr proxies, "present"
#     means by node target (branches in separate tracing contexts can produce
#     distinct proxies for the same nn module attr); the proxy from the first
#     branch is chosen as the canonical representative.
#   * unique_per_branch[i]: proxies lifted by branch i, not shared, and not
#     already assigned to an earlier branch's unique block. With N > 2 a
#     freevar can be lifted by some but not all branches; the first such branch
#     claims it, and later branches that also lift it reuse the same placeholder.
#     For N == 2 any non-shared freevar is lifted by exactly one branch -> no-op.
# Each block is sorted by node name for determinism.
#
# Side effect: each graph is rewritten in-place so its placeholders follow the
# 1 + N block layout: shared block (no suffix), then one block per branch
# (suffixed with "_<branch_name>") holding that branch's unique freevars. A
# branch graph wires its inner uses to whichever block holds the placeholder
# for the freevar it lifted (its own block, or the earlier branch that
# claimed it); the remaining blocks become unused placeholders for signature
# alignment.
def _merge_graph_inputs(
    graphs: list[torch.fx.Graph],
    lifted_freevars: list[dict[Proxy, Proxy]],
    names: list[str],
) -> tuple[list[Proxy], list[list[Proxy]]]:
    n = len(graphs)
    if n != len(lifted_freevars) or n != len(names):
        raise AssertionError(
            "Expected graphs, lifted_freevars and names to have the same length"
        )
    if n == 0:
        raise AssertionError("Expected at least one graph")

    # Step 1: pick a canonical proxy for every distinct outer freevar across
    # branches, deduplicating get_attrs that share a target. A canonical proxy
    # is shared iff every branch contributed to it.
    get_attr_canonical: dict[Any, Proxy] = {}
    per_branch_outer_to_canonical: list[dict[Proxy, Proxy]] = []
    canonical_branch_count: Counter[Proxy] = Counter()
    for branch_lifted in lifted_freevars:
        outer_to_canonical: dict[Proxy, Proxy] = {}
        for outer in branch_lifted:
            canonical = outer
            if outer.node.op == "get_attr":
                target = outer.node.target
                canonical = get_attr_canonical.setdefault(target, outer)
            outer_to_canonical[outer] = canonical
        per_branch_outer_to_canonical.append(outer_to_canonical)
        canonical_branch_count.update(set(outer_to_canonical.values()))

    shared_canonical = {c for c, count in canonical_branch_count.items() if count == n}

    # Step 2: derive the shared block and the per-branch unique blocks. Plain
    # proxies are the same object across branches, so a single canonical entry
    # covers all of them; for shared get_attrs the canonical is the branch-0
    # proxy. A non-shared canonical lifted by multiple branches is assigned
    # to the first branch that lifted it.
    def _sort_by_name(vars: Iterable[Proxy]) -> list[Proxy]:
        return sorted(vars, key=lambda var: var.node.name)

    shared = _sort_by_name(shared_canonical)
    claimed_canonical: set[Proxy] = set(shared_canonical)
    unique_per_branch: list[list[Proxy]] = []
    for outer_to_canonical in per_branch_outer_to_canonical:
        branch_unique = []
        for outer, canonical in outer_to_canonical.items():
            if canonical in claimed_canonical:
                continue
            branch_unique.append(outer)
            claimed_canonical.add(canonical)
        unique_per_branch.append(_sort_by_name(branch_unique))

    # For N branches the merged signature has 1 + N blocks: shared (no suffix)
    # then one suffixed block per branch. Within each block proxies are
    # ordered by node name for determinism.
    def fixup_branch_inps(
        graph: torch.fx.Graph,
        branch_lifted: dict[Proxy, Proxy],
        outer_to_canonical: dict[Proxy, Proxy],
    ) -> None:
        # Reverse-map canonical -> this branch's outer proxy so we can find the
        # old placeholder to replace when emitting the shared block.
        canonical_to_branch_outer = {c: o for o, c in outer_to_canonical.items()}

        def _insert_or_replace_phs(new_args: Sequence[Proxy], name_suffix: str) -> None:
            for arg in new_args:
                new_ph = graph.placeholder(arg.node.name + name_suffix)
                new_ph.meta = arg.node.meta
                # If this branch lifted `arg` (directly or via a shared
                # get_attr target), wire the new placeholder to the existing
                # uses and erase the old placeholder.
                local_outer = canonical_to_branch_outer.get(arg, arg)
                if local_outer in branch_lifted:
                    old_ph = branch_lifted[local_outer].node
                    old_ph.replace_all_uses_with(new_ph)
                    # replace_all_uses_with doesn't clean users. Clean it manually so that we could erase it.
                    old_ph.users = {}
                    graph.erase_node(old_ph)

        first_not_ph_node = next(
            node for node in graph.nodes if node.op != "placeholder"
        )
        with graph.inserting_before(first_not_ph_node):
            _insert_or_replace_phs(shared, "")
            for other_name, other_unique in zip(names, unique_per_branch):
                _insert_or_replace_phs(other_unique, "_" + other_name)

    for graph, branch_lifted, outer_to_canonical in zip(
        graphs, lifted_freevars, per_branch_outer_to_canonical
    ):
        fixup_branch_inps(graph, branch_lifted, outer_to_canonical)

    return shared, unique_per_branch


class CondHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.cond"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from . import ListVariable

        self.supports_input_mutation = not torch.is_grad_enabled()
        self.supports_aliasing = not torch.is_grad_enabled()

        args, kwargs = LazyVariableTracker.realize_all((args, kwargs))

        for i, k in enumerate(["pred", "true_fn", "false_fn", "operands"]):
            if v := kwargs.pop(k, None):
                if i != len(args):
                    raise AssertionError(
                        "did not provide the right number of non-keyword args"
                    )
                args.append(v)

        # TODO(voz): Support fake tensor dispatch for recursive
        # ops - see torch/dispatch/_dispatcher.py
        if len(args) != 4 or kwargs:
            unimplemented(
                gb_type="torch.cond: improper args/kwargs",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation=f"torch.cond expects 4 positional arguments (got {len(args)}) "
                f"and no keyword arguments (got {len(kwargs)}) "
                "Usage: cond(pred, cond_fn, body_fn, operands)",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # Specialize into one of the branches since pred is constant
        pred, true_fn, false_fn, operands = args
        if ConstantVariable.is_constant_vt(args[0]):
            warnings.warn(
                "Pred is a Python constant. When used with torch.cond, it specializes on one of the branches."
                " If you want torch.cond to preserve two branches, please make the predicate a boolean tensor or a SymBool.",
                UserWarning,
            )
            if pred.as_python_constant():
                return true_fn.call_function(tx, unpack_iterable(tx, operands), {})
            else:
                return false_fn.call_function(tx, unpack_iterable(tx, operands), {})

        # predicate
        pred = pred.realize()
        if not ConstantVariable.is_constant_vt(pred) and type(pred) not in (
            TensorVariable,
            SymNodeVariable,
        ):
            unimplemented(
                gb_type="torch.cond: improper predicate",
                context=str(pred),
                explanation="Expected `pred` to be a bool or a boolean tensor with a single item "
                f"but got {str(type(pred))} with original python type {str(pred.python_type())}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # operands
        if not isinstance(operands, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.cond: improper operands",
                context=str(operands),
                explanation="Expected `operands` to be a list/tuple "
                f"but got {operands.python_type()}.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        operands_seq = unpack_iterable(tx, operands)
        if not only_consist_of(
            operands, (TensorVariable, ConstantVariable, SymNodeVariable)
        ):
            unimplemented(
                gb_type="torch.cond: improper operands contents",
                context=str(operands),
                explanation="Expected `operands` to be a list/tuple of pytrees that only consists of tensor leaves.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        # branches
        _check_supported_callable_arg(tx, true_fn, "true_fn")
        _check_supported_callable_arg(tx, false_fn, "false_fn")

        # Our strategy for tracing the true/false branches of cond
        # are to checkpoint our graphstate, run the true branch,
        # roll it back to the checkpoint, and run the false
        # branch, and then merge the graphstates.  Well, perhaps
        # "merge" is too strong a word: we mostly assert that
        # the resulting graphstates have to be the same.
        #
        # We only permit guards to diverge (we union the guards from
        # both branches).  In particular, this means that side
        # effects are NOT permitted inside true/false branches; this
        # would be difficult to implement, because of the path
        # explosion problem.

        def speculate_branch(
            branch: bool,
        ) -> tuple[VariableTracker, OutputSpec, torch.fx.Graph, dict[Proxy, Proxy]]:
            # NB: 0 is predicate
            ix = 1 if branch else 2
            if self._HOP_NAME is None:
                raise AssertionError("_HOP_NAME must be set")
            # TODO: Support kwargs
            (
                (ret_val, ret_spec),
                ret_graph,
                ret_lifted_freevars,
            ) = speculate_subgraph(
                tx,
                args[ix],
                operands_seq,
                {},
                self._HOP_NAME,
                source_target=self.value,
                should_flatten_outputs=True,
                # TODO - removing consts from control flow ops need more work
                remove_consts_from_outputs=False,
                supports_input_mutation=self.supports_input_mutation,
                supports_aliasing=self.supports_aliasing,
            )

            # need to ensure we increase epoch so we don't memoize unbacked bindings
            # across different subgraphs which can interfere with runtime assertion
            # generation.
            if tx.fake_mode is None:
                raise AssertionError("tx.fake_mode must not be None")
            tx.fake_mode.epoch += 1

            if not only_consist_of(ret_val, (TensorVariable, ConstantVariable)):
                unimplemented(
                    gb_type="torch.cond: unsupported branch return type",
                    context=str(ret_val),
                    explanation="Expected branches to return a possibly nested pytree of tensors or constant ints.",
                    hints=[
                        *graph_break_hints.USER_ERROR,
                    ],
                )
            for ret in unpack_iterable(tx, ret_val):
                if ret.is_python_constant() and not isinstance(
                    ret.as_python_constant(), int
                ):
                    unimplemented(
                        gb_type="torch.cond: unsupported branch return type (constant non-int)",
                        context=str(ret_val),
                        explanation="Constants returned from branches must be ints.",
                        hints=[
                            *graph_break_hints.USER_ERROR,
                        ],
                    )
            return ret_val, ret_spec, ret_graph, ret_lifted_freevars

        (true_r, true_spec, true_graph, true_lifted_freevars) = speculate_branch(True)
        true_nn_modules = dict(tx.output.nn_modules)

        (
            false_r,
            false_spec,
            false_graph,
            false_lifted_freevars,
        ) = speculate_branch(False)
        false_nn_modules = dict(tx.output.nn_modules)

        same_spec = _make_inlined(tx, pytree.TreeSpec.__eq__)(
            true_spec.treespec, false_spec.treespec
        ).as_python_constant()
        # 3.14: NotImplemented cannot be converted to bool
        if same_spec is not NotImplemented and not same_spec:
            unimplemented(
                gb_type="torch.cond: differing branch outputs",
                context=f"true_spec: {true_spec.treespec}, false_spec: {false_spec.treespec}, same_spec: {same_spec}",
                explanation="Expected branches to return the same pytree structure.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )

        true_r = _hoist_bool_outputs(tx, (true_graph, false_graph), true_spec, true_r)
        shared, (unique_true, unique_false) = _merge_graph_inputs(
            [true_graph, false_graph],
            [true_lifted_freevars, false_lifted_freevars],
            ["true_branch", "false_branch"],
        )

        true_name = tx.output.install_subgraph(
            "cond_true",
            torch.fx.GraphModule(true_nn_modules, true_graph),
        )
        false_name = tx.output.install_subgraph(
            "cond_false",
            torch.fx.GraphModule(false_nn_modules, false_graph),
        )

        true_node = make_attr(tx, true_name)
        false_node = make_attr(tx, false_name)

        p_args = (
            pred.as_proxy(),
            true_node,
            false_node,
            tuple(shared + unique_true + unique_false),
        )

        return _call_function_and_unflatten_output(
            tx,
            torch.ops.higher_order.cond,
            p_args,
            {},
            None,
            true_spec,
            true_r,
        )


class SwitchHigherOrderVariable(TorchHigherOrderOperatorVariable):
    _HOP_NAME = "torch.switch"
    _ALLOW_FALLBACK_TO_EAGER = False
    supports_input_mutation = False
    supports_aliasing = False

    def _call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: Sequence[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch._higher_order_ops.switch import _get_branch

        from . import ListVariable

        self.supports_input_mutation = not torch.is_grad_enabled()

        args, kwargs = LazyVariableTracker.realize_all((args, kwargs))

        for i, k in enumerate(["index", "branches", "operands"]):
            if v := kwargs.pop(k, None):
                if i != len(args):
                    raise AssertionError(
                        "did not provide the right number of non-keyword args"
                    )
                args.append(v)

        if len(args) != 3 or kwargs:
            unimplemented(
                gb_type="torch.switch: improper args/kwargs",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation=f"torch.switch expects 3 positional arguments (got {len(args)}) "
                f"and no keyword arguments (got {len(kwargs)}) "
                "Usage: switch(index, branches, operands)",
                hints=[*graph_break_hints.USER_ERROR],
            )

        index, branches, operands = args
        if ConstantVariable.is_constant_vt(index):
            # Specialize into one of the branches since index is constant.
            warnings.warn(
                "Index is a Python constant. When used with torch.switch, it specializes on one of the branches."
                " If you want torch.switch to preserve the branches, please make the index a tensor or SymInt.",
                UserWarning,
            )
            idx = index.as_python_constant()
            branch_fns = branches.unpack_var_sequence(tx)
            return _get_branch(branch_fns, idx).call_function(
                tx, operands.unpack_var_sequence(tx), {}
            )

        # index
        index = index.realize()
        if not ConstantVariable.is_constant_vt(index) and type(index) not in (
            TensorVariable,
            SymNodeVariable,
        ):
            unimplemented(
                gb_type="torch.switch: improper index",
                context=str(index),
                explanation="Expected index to be an int or a tensor with a single item "
                f"but got {str(type(index))} with original python type {str(index.python_type())}.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        # operands
        if not isinstance(operands, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.switch: improper operands",
                context=str(operands),
                explanation=f"Expected operands to be a list/tuple "
                f"but got {operands.python_type()}.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        operands_seq = operands.unpack_var_sequence(tx)
        if not only_consist_of(
            operands, (TensorVariable, ConstantVariable, SymNodeVariable)
        ):
            unimplemented(
                gb_type="torch.switch: improper operands contents",
                context=str(operands),
                explanation="Expected `operands` to be a list/tuple of pytrees that only consists of tensor leaves.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        # branches
        if not isinstance(branches, (ListVariable, TupleVariable)):
            unimplemented(
                gb_type="torch.switch: improper branches",
                context=str(branches),
                explanation="Expected branches to be a list/tuple of callables.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        branch_fns = branches.unpack_var_sequence(tx)
        if len(branch_fns) == 0:
            unimplemented(
                gb_type="torch.switch: empty branches",
                context=str(branches),
                explanation="Expected at least one branch.",
                hints=[*graph_break_hints.USER_ERROR],
            )

        for i, branch_fn in enumerate(branch_fns):
            _check_supported_callable_arg(tx, branch_fn, f"branch{i}")

        # Our strategy for tracing the branches of switch mirrors cond: each
        # branch is speculated in isolation and the resulting graphs are
        # merged, asserting the output specs agree. Side effects are not
        # permitted inside branches because of the path-explosion problem.
        def speculate_branch(
            func,
        ) -> tuple[VariableTracker, OutputSpec, torch.fx.Graph, dict[Proxy, Proxy]]:
            if self._HOP_NAME is None:
                raise AssertionError("_HOP_NAME must be set")
            (
                (ret_val, ret_spec),
                ret_graph,
                ret_lifted_freevars,
            ) = speculate_subgraph(
                tx,
                func,
                operands_seq,
                {},
                self._HOP_NAME,
                source_target=self.value,
                should_flatten_outputs=True,
                remove_consts_from_outputs=False,
                supports_input_mutation=self.supports_input_mutation,
                supports_aliasing=self.supports_aliasing,
            )

            # need to ensure we increase epoch so we don't memoize unbacked bindings
            # across different subgraphs which can interfere with runtime assertion
            # generation.
            if tx.fake_mode is None:
                raise AssertionError("tx.fake_mode must not be None")
            tx.fake_mode.epoch += 1

            if not only_consist_of(
                ret_val, (TensorVariable, ConstantVariable), allow_none=True
            ):
                unimplemented(
                    gb_type="torch.switch: unsupported branch return type",
                    context=str(ret_val),
                    explanation="Expected branches to return a possibly nested pytree of tensor or constant int/None leaves.",
                    hints=[*graph_break_hints.USER_ERROR],
                )
            for ret in ret_val.unpack_var_sequence(tx):
                if ret.is_python_constant():
                    const = ret.as_python_constant()
                    # Python floats in branch outputs are blocked upstream by
                    # validate_subgraph_output_types (shared HOP gate); we
                    # mirror the whitelist here to keep the error specific to
                    # torch.switch. bool is implicitly accepted via the int check.
                    if not (isinstance(const, int) or const is None):
                        unimplemented(
                            gb_type="torch.switch: unsupported branch return type (constant)",
                            context=str(ret_val),
                            explanation="Constants returned from branches must be int or None.",
                            hints=[*graph_break_hints.USER_ERROR],
                        )
            return ret_val, ret_spec, ret_graph, ret_lifted_freevars

        branch_states: list[Any] = []
        branch_nn_modules: list[Any] = []
        for f in branch_fns:
            branch_states.append(speculate_branch(f))
            branch_nn_modules.append(dict(tx.output.nn_modules))
        branch_rets, branch_specs, branch_graphs, branch_lifted_freevars = zip(
            *branch_states
        )

        for i, (spec_a, spec_b) in enumerate(itertools.pairwise(branch_specs)):
            same_spec = _make_inlined(tx, pytree.TreeSpec.__eq__)(
                spec_a.treespec, spec_b.treespec
            ).as_python_constant()
            # 3.14: NotImplemented cannot be converted to bool
            if same_spec is not NotImplemented and not same_spec:
                unimplemented(
                    gb_type="torch.switch: differing branch outputs",
                    context=f"branch{i}: {spec_a.treespec}, branch{i + 1}: {spec_b.treespec}, same_spec: {same_spec}",
                    explanation="Expected branches to return the same pytree structure.",
                    hints=[*graph_break_hints.USER_ERROR],
                )

        first_result = _hoist_bool_outputs(
            tx, branch_graphs, branch_specs[0], branch_rets[0]
        )

        # Merge lifted freevars across all branches so they all share the same
        # placeholder signature. Branches may capture different free variables
        # (e.g. different nn module attrs), so we union them and add missing
        # placeholders to any branch graph that lacks them.
        branch_names_for_merge = [f"branch{i}" for i in range(len(branch_fns))]
        shared, unique_per_branch = _merge_graph_inputs(
            list(branch_graphs),
            list(branch_lifted_freevars),
            branch_names_for_merge,
        )
        all_lifted = shared + [u for branch in unique_per_branch for u in branch]

        branch_names = [
            tx.output.install_subgraph(
                f"switch_branch{i}",
                GraphModule(branch_nn_modules[i], graph),
            )
            for i, graph in enumerate(branch_graphs)
        ]

        branch_nodes = [make_attr(tx, name) for name in branch_names]

        p_args = (
            index.as_proxy(),
            branch_nodes,
            tuple(all_lifted),
        )

        return _call_function_and_unflatten_output(
            tx,
            torch.ops.higher_order.switch,
            p_args,
            {},
            None,
            branch_specs[0],
            first_result,
        )
