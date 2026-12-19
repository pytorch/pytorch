# mypy: allow-untyped-defs
import contextlib
import functools
import operator
from collections.abc import Callable
from typing import Any

import torch
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch._C import DispatchKey
from torch._higher_order_ops.auto_functionalize import (
    can_auto_functionalize,
    do_auto_functionalize_v2,
)
from torch._higher_order_ops.utils import (
    _check_alias_and_mutation,
    _fake_mode_handler,
    _find_or_create_fake_mode,
    _maybe_fake_tracing,
    _maybe_run_with_interpreter,
    autograd_not_implemented,
    check_meta_consistency,
    fill_none_with_masks,
    filter_with_masks,
    get_graph_output_example_values,
    HopInstance,
    materialize_as_graph,
    reenter_make_fx,
    validate_subgraph_args_types,
)
from torch._library.effects import EffectType
from torch._ops import HigherOrderOperator
from torch._subclasses.fake_tensor import (
    CppFakeTensorMode,
    FakeTensorMode,
    maybe_clear_fake_constant,
)
from torch.fx.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    ProxyTorchDispatchMode,
    track_tensor_tree,
)


def _validate_num_effect_tokens(num_effect_tokens, num_carries=None):
    if type(num_effect_tokens) is not int or num_effect_tokens not in (0, 1):
        raise ValueError("num_effect_tokens must be 0 or 1")
    if num_carries is not None and num_effect_tokens > num_carries:
        raise ValueError("effect token is missing from carried_inputs")


def _graph_has_effects(gm):
    from torch._higher_order_ops.effects import has_effects, with_effects

    for submodule in gm.modules():
        if not isinstance(submodule, torch.fx.GraphModule):
            continue
        for node in submodule.graph.nodes:
            if node.op != "call_function":
                continue
            nested_tokens = 0
            if node.target in (while_loop_op, while_loop_stack_output_op):
                nested_tokens = node.kwargs.get("num_effect_tokens", 0)
                _validate_num_effect_tokens(nested_tokens)
            if nested_tokens or node.target is with_effects or has_effects(node.target):
                return True
    return False


def _can_thread_ordered_token(ctx, mode):
    # Inside another HOP's subgraph (torch.cond, map, scan), mode._tokens still
    # holds the enclosing graph's token, and an effect there bakes it into the
    # subgraph as a constant. Only reuse a token that entered the graph being
    # traced as a placeholder.
    from torch._higher_order_ops.effects import with_effects
    from torch.fx.experimental.proxy_tensor import get_proxy_mode, get_proxy_slot

    proxy_mode = get_proxy_mode()
    if proxy_mode is None:
        return True
    token = mode._tokens.get(EffectType.ORDERED)
    if token is None:
        return False
    node = get_proxy_slot(
        ctx.unwrap_tensors((token,))[0],
        proxy_mode.tracer,
        None,
        lambda t: t.proxy.node,
    )
    # Each op that threads a token takes it as an input and returns the new
    # one as output 0.
    while isinstance(node, torch.fx.Node) and node.target is operator.getitem:
        src, idx = node.args[0], node.args[1]
        if idx != 0 or not isinstance(src, torch.fx.Node):
            break
        if src.target is with_effects:
            node = src.args[0]
        elif src.target is while_loop_op and src.kwargs.get("num_effect_tokens"):
            carried = src.args[2]
            node = carried[0] if isinstance(carried, (tuple, list)) else None
        elif src.target is torch.ops.higher_order.invoke_subgraph:
            node = src.args[2]
        else:
            break
    return isinstance(node, torch.fx.Node) and node.op == "placeholder"


class WhileLoopOp(HigherOrderOperator):
    def __init__(self) -> None:
        super().__init__("while_loop")

    def __call__(
        self,
        cond_fn: Callable,
        body_fn: Callable,
        carried_inputs: tuple[torch.Tensor | int | float | bool],
        additional_inputs: tuple[torch.Tensor | torch.SymInt | int, ...],
        /,
        *,
        mutated_arg_indices: str = "",
        num_effect_tokens: int = 0,
    ):
        if not isinstance(carried_inputs, (tuple, list)):
            raise RuntimeError(
                f"carried_inputs must be a tuple or list, got {type(carried_inputs)}"
            )
        if not isinstance(additional_inputs, (tuple, list)):
            raise RuntimeError(
                f"additional_inputs must be a tuple or list, got {type(additional_inputs)}"
            )

        _validate_num_effect_tokens(num_effect_tokens, len(carried_inputs))
        if num_effect_tokens and carried_inputs[0] is None:
            # Backends that keep effect tokens lifted, such as aot_eager, pass
            # None for them at runtime.
            from torch._higher_order_ops.effects import new_token_tensor

            carried_inputs = type(carried_inputs)(
                (new_token_tensor(), *carried_inputs[1:])
            )
        validate_subgraph_args_types(carried_inputs)
        validate_subgraph_args_types(additional_inputs)
        kwargs: dict[str, Any] = {}
        if mutated_arg_indices:
            kwargs["mutated_arg_indices"] = mutated_arg_indices
        if num_effect_tokens:
            kwargs["num_effect_tokens"] = num_effect_tokens
        # pyrefly: ignore [missing-attribute]
        return super().__call__(
            cond_fn,
            body_fn,
            carried_inputs,
            additional_inputs,
            **kwargs,
        )

    # pyrefly: ignore [bad-override]
    def gen_schema(
        self,
        cond_fn,
        body_fn,
        carried_inputs,
        additional_inputs,
        mutated_arg_indices="",
        num_effect_tokens=0,
    ):
        from torch._higher_order_ops.schema import HopSchemaGenerator
        from torch._higher_order_ops.utils import materialize_as_graph

        _validate_num_effect_tokens(num_effect_tokens, len(carried_inputs))
        all_inputs = carried_inputs + additional_inputs

        cond_gm: torch.fx.GraphModule = (
            cond_fn
            if isinstance(cond_fn, torch.fx.GraphModule)
            else materialize_as_graph(cond_fn, all_inputs)
        )
        body_gm: torch.fx.GraphModule = (
            body_fn
            if isinstance(body_fn, torch.fx.GraphModule)
            else materialize_as_graph(body_fn, all_inputs)
        )

        body_outputs = get_graph_output_example_values(body_gm)
        mutated_inputs = (
            {int(i) for i in mutated_arg_indices.split(",") if i}
            if mutated_arg_indices
            else set()
        )

        schema_gen = HopSchemaGenerator(self)
        schema_gen.add_arg("cond_fn", cond_gm)
        schema_gen.add_arg("body_fn", body_gm)

        for idx, arg in enumerate(carried_inputs):
            schema_gen.add_arg(
                f"carried_input{idx}", arg, is_mutated=idx in mutated_inputs
            )

        for idx, arg in enumerate(additional_inputs):
            additional_idx = len(carried_inputs) + idx
            schema_gen.add_arg(
                f"additional_input{idx}",
                arg,
                is_mutated=additional_idx in mutated_inputs,
            )

        for out in body_outputs:
            schema_gen.add_output(out)

        schema_gen.add_schema_tree_spec(
            cond_fn,
            body_fn,
            carried_inputs,
            additional_inputs,
        )
        return schema_gen.gen_schema()


while_loop_op = WhileLoopOp()


def while_loop(cond_fn, body_fn, carried_inputs):
    r"""
    Run ``body_fn(*carried_inputs)`` while ``cond_fn(*carried_inputs)`` returns
    a True scalar tensor. Returns the output of body_fn or initial
    carried_inputs.

    .. warning::

        `torch.while_loop` is a prototype feature in PyTorch. It has limited support for input and output types and
        doesn't support training currently. Please look forward to a more stable implementation in a future version of PyTorch.
        Read more about feature classification at: https://pytorch.org/blog/pytorch-feature-classification-changes/#prototype

    `while_loop` is a structured control flow operator. It preserves the loop semantic across the torch.compile and torch.export.

    `while_loop` is equivalent to the following::

        def while_loop(cond_fn, body_fn, carried_inputs):
            val = carried_inputs
            while cond_fn(*val):
                val = body_fn(*val)
            return val

    Args:
        cond_fn (Callable): A callable function that returns a boolean Scalar tensor or a python boolean.

        body_fn (Callable): A callable function that takes the same inputs as `cond_fn` and returns a tuple of tensors or ints

        carried_inputs (Tuple of possibly nested dict/list/tuple of tensors or ints): A tuple of inputs to cond_fn and body_fn.
            It's also the initial value of states that are carried across iterations. Note that when pass an integer as carry,
            the corresponding return of while_loop will be another int with unknown values because we don't know how many
            iterations while_loop will run.

    Example 1::

        def cond_fn(iter, x):
            return iter.sum() < 10


        def body_fn(iter, x):
            return iter + 1, x.sin()


        while_loop(cond_fn, body_fn, (torch.zeros(1), torch.randn(3, 4)))

    Example 2::

        def cond_fn(int_iter, x):
            return 2 * int_iter < x.shape[0]


        def body_fn(int_iter, x):
            return int_iter + 1, x + int_iter


        while_loop(cond_fn, body_fn, (0, torch.randn(3, 4)))

    Restrictions:

        - body_fn must return tensors or int with the same metadata (e.g.shape, dtype) as inputs.

        - body_fn and cond_fn must not in-place mutate the carried_inputs. A clone before the mutation is required.

        - body_fn and cond_fn must not mutate python variables (e.g. list/dict) created outside of the body_fn.

        - body_fn and cond_fn's output cannot alias any of the inputs. A clone is required.

        - During inference, body_fn and cond_fn can in-place mutate tensors that are not
          carried_inputs, such as module buffers and captured tensors from the enclosing scope.

    """

    # Currently, additional_inputs is not a user-facing input. It will be automatically set in dynamo.
    # parameters and buffers accessed in cond_fn or body_fn or tensor closures will become additional_inputs.
    additional_inputs: tuple = ()

    # The reason we flatten the output before calling into dynamo is that
    # we want to create a consistent input ordering for cond_fn and body_fn.
    # and we also want to the input ordering matches the output ordering.
    # Also see NOTE: [why we cannot use "automatic" for while_loop]
    # Construct flat cond_fn and flat_body_fn, which takes flattened inputs
    flat_inputs, in_spec = pytree.tree_flatten((carried_inputs, additional_inputs))

    def flat_cond_fn(*flat_args):
        carried, additional = pytree.tree_unflatten(flat_args, in_spec)
        return cond_fn(*carried, *additional)

    def flat_body_fn(*flat_args):
        carried, additional = pytree.tree_unflatten(flat_args, in_spec)
        return body_fn(*carried, *additional)

    if torch.compiler.is_dynamo_compiling():
        return while_loop_op(flat_cond_fn, flat_body_fn, tuple(flat_inputs), tuple())

    def _validate_input(cond_fn, body_fn, carried_inputs):
        from torch._higher_order_ops.utils import validate_subgraph_args_types

        if not callable(cond_fn) or not callable(body_fn):
            raise RuntimeError("Expect cond_fn and body_fn to be callable.")

        validate_subgraph_args_types(flat_inputs)

        if not pytree.tree_all(
            lambda t: isinstance(t, (torch.Tensor, torch.SymInt, int)), carried_inputs
        ):
            raise RuntimeError(
                "Expect carried_inputs to be a tuple of possibly nested dict/list/tuple that only"
                f"consists of tensor or int leaves, but got {carried_inputs}."
            )

    _validate_input(cond_fn, body_fn, carried_inputs)

    # Dynamo is expecting a callable with "__code__" attribute.
    # We cannot directly pass cond_op to it. So we wrap it in a dummy function.
    def _while_loop_op_wrapper(*args, **kwargs):
        return while_loop_op(*args, **kwargs)

    from torch._higher_order_ops.utils import _hop_compile_and_call

    return _hop_compile_and_call(
        _while_loop_op_wrapper,
        (flat_cond_fn, flat_body_fn, tuple(flat_inputs), tuple()),
    )


@while_loop_op.py_impl(DispatchKey.CompositeExplicitAutograd)
def while_loop_dense(
    cond_fn,
    body_fn,
    carried_inputs,
    additional_inputs,
    stack_output=False,
    mutated_arg_indices="",
    num_effect_tokens=0,
):
    carried_vals = carried_inputs

    def _validate_cond_output(pred):
        if (
            isinstance(pred, torch.Tensor)
            and pred.size() == torch.Size([])
            and pred.dtype == torch.bool
        ) or isinstance(pred, bool):
            return
        else:
            raise RuntimeError(
                f"cond_fn must return a boolean scalar tensor or a boolean but got {pred}"
            )

    if not isinstance(carried_inputs, (tuple, list)):
        raise RuntimeError(
            f"carried_inputs must be a tuple or list but got {type(carried_inputs)}"
        )

    # Check condition and set up flag
    should_loop = cond_fn(*carried_vals, *additional_inputs)
    _validate_cond_output(should_loop)

    if not should_loop:
        if stack_output:
            return tuple(
                val.unsqueeze(0).clone() if isinstance(val, torch.Tensor) else val
                for val in carried_vals
            )
        else:
            return tuple(
                val.clone() if isinstance(val, torch.Tensor) else val
                for val in carried_vals
            )

    outputs: list[list[torch.Tensor]] = [[] for _ in carried_vals]

    while should_loop:
        out = body_fn(*carried_vals, *additional_inputs)
        if stack_output:
            for i, o in enumerate(out):
                outputs[i].append(o)

        if not isinstance(out, tuple):
            raise AssertionError(f"body_fn should return a tuple but got {type(out)}")
        if len(out) != len(carried_inputs):
            raise AssertionError(
                f"body_fn should return the same number of elements as carried_inputs, got {len(out)} vs {len(carried_inputs)}"
            )
        carried_vals = out

        should_loop = cond_fn(*carried_vals, *additional_inputs)

    if stack_output:
        outs: list[torch.Tensor] = []
        for out in outputs:
            outs.append(torch.stack(out, dim=0))
        return tuple(outs)

    return carried_vals


@while_loop_op.py_autograd_impl
def while_loop_autograd(
    cond_fn,
    body_fn,
    operands,
    additional_inputs,
    mutated_arg_indices="",
    num_effect_tokens=0,
):
    if num_effect_tokens:
        raise NotImplementedError(
            "effects in torch.while_loop are not supported with autograd"
        )
    return WhileLoopAutogradOp.apply(
        cond_fn,
        body_fn,
        len(operands),
        len(additional_inputs),
        *operands,
        *additional_inputs,
    )


def _create_unbacked_symint(
    fake_mode: FakeTensorMode | CppFakeTensorMode, ignore_fresh_unbacked_symbols: bool
) -> torch.SymInt:
    if fake_mode is None or fake_mode.shape_env is None:
        raise AssertionError("Must provide a fake_mode with shape_env.")
    ctx = (
        contextlib.nullcontext()
        if not ignore_fresh_unbacked_symbols
        else fake_mode.shape_env.ignore_fresh_unbacked_symbols()
    )
    with ctx:
        return fake_mode.shape_env.create_unbacked_symint()


@while_loop_op.py_impl(ProxyTorchDispatchMode)
def while_loop_tracing(
    mode,
    cond_fn,
    body_fn,
    carried_inputs,
    additional_inputs,
    stack_output=False,
    mutated_arg_indices="",
    num_effect_tokens=0,
):
    op = while_loop_stack_output_op if stack_output else while_loop_op

    def _trace_while_loop(
        proxy_mode,
        op,
        cond_fn,
        body_fn,
        carried_inputs,
        additional_inputs,
        mutated_arg_indices,
        num_effect_tokens,
    ):
        # NOTE [unspecialize int carry with unbacked symints]
        # When we support int carry, we'll also need to support int output of body_fn because.
        # previous iteration's output is next iteration's input and they must match.
        # For carries, when we start tracing while_loop, they can be
        #   - constants e.g. (0, [1, 3])
        #   - backed symints (x.shape[0], [x.shape[1] + x.stride[1], x.shape[2]])
        #   - unbacked symints e.g. (u0, [u0 + u1, u2])
        #   We choose the most conservative design: in all cases, we create new unbacked symints to trace the
        #   subgraph. It's possible to do some analysis on initial carry and the output of first
        #   iteration to determine a better range for the output unbacked symbol e.g. when input is an unbacked
        #   symint >= 0 before the while_loop but in general this is difficult because we don't know
        #   the number of iterations. Users would have to re-constrain the unbacked symint in subgraph if needed.
        #
        # For output of fake cond_fn, it could be constant bool or SymBool (e.g. return x.shape[0] < 4,
        #   where x.shape[0] can be either static of dynamic). In the case of constant bool, we should do a
        #   specialization (NYI).

        # For output of fake body_fn, it could be all three types though from user's point of view,
        # they're all integers e.g.

        #   init_carry = (0, s0, u1, t)
        #   def body_fn(u0, s0, u1, t):
        #     ...
        #     return (t.shape[0], t.shape[1], t.shape[2], y + 1)
        #
        #   It may seem that a constant output isn't possible: users shouldn't write a while_loop
        #   that always return 0. But it could be that a shape is not set as dynamic properly (e.g.
        #   automatic dynamic hasn't been triggered).
        #
        #   For this reason, we treat int, symint outputs in the same way:
        #   - they can match against any of int, symint carry
        #   - we unspecialize them with new unbacked symints in fake while_loop
        #   Similarly, we could do some analysis to refine the output ranges but it's easier to start with
        #   fresh unbacked symints. One surprising case can be: an input unbacked symint is constrained by
        #   users to be >= 0 (either before while_loop or inside body_fn) and it increments by 1 in each
        #   iteration. Ideally, we should know that the final output is >= 0 but we didn't constrain the
        #   unbacked symint output of subgraph as of today because this requires a smart range analysis.
        fake_mode = _find_or_create_fake_mode()

        def _unspecialize_carried_inputs(x):
            if isinstance(x, (int, torch.SymInt)):
                return _create_unbacked_symint(
                    fake_mode, ignore_fresh_unbacked_symbols=True
                )
            # Note: [unspecialize constant tensor carry]
            # We need to disable constant specialization for tensor inputs that become loop carries.
            # Here's the problem: when a user creates a constant tensor e.g. torch.tensor(0), PyTorch calls aten.lift_fresh_copy
            # to create a safe copy (avoiding aliasing issues), which creates a FakeTensor with constant=True.
            # But when this FakeTensor becomes a loop carry, we have a problem:
            # - Operations like .item() will read the constant value and bake it into the traced code
            # - This is incorrect because carry variables change between loop iterations
            # - The traced code would use the wrong constant value for all iterations
            # Solution: We clone the constant tensors and mark the cloned tensor as non-constant so they won't
            # be specialized to fixed values during tracing body_fn or cond_fn.
            elif isinstance(x, torch.Tensor):
                x = x.clone()
                maybe_clear_fake_constant(x)
            return x

        with disable_proxy_modes_tracing():
            unspecialized_carried_inputs = pytree.tree_map_only(
                (int, torch.SymInt, torch.Tensor),
                # For temporarily created unbacked symints, we don't need to bind them to any proxy
                lambda x: _unspecialize_carried_inputs(x),
                carried_inputs,
            )

            def produce_graph(fn):
                cloned_carried_inputs = pytree.tree_map_only(
                    torch.Tensor, lambda x: x.clone(), unspecialized_carried_inputs
                )
                return reenter_make_fx(fn)(*cloned_carried_inputs, *additional_inputs)

            cond_graph = produce_graph(cond_fn)
            body_graph = produce_graph(body_fn)

        next_name = None
        i = 0
        # pyrefly: ignore [bad-assignment]
        while not next_name:
            candidate = f"while_loop_cond_graph_{i}"
            if hasattr(proxy_mode.tracer.root, candidate):
                i += 1
            else:
                next_name = candidate
        cond_graph_name = next_name
        body_graph_name = f"while_loop_body_graph_{i}"
        if hasattr(proxy_mode.tracer.root, body_graph_name):
            raise AssertionError(
                f"proxy_mode.tracer.root already has attribute {body_graph_name}"
            )

        proxy_mode.tracer.root.register_module(cond_graph_name, cond_graph)
        proxy_mode.tracer.root.register_module(body_graph_name, body_graph)

        args = (cond_graph, body_graph, carried_inputs, additional_inputs)
        kwargs: dict[str, Any] = {}
        if not stack_output and mutated_arg_indices:
            kwargs["mutated_arg_indices"] = mutated_arg_indices
        if not stack_output and num_effect_tokens:
            kwargs["num_effect_tokens"] = num_effect_tokens

        proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, args)

        out_proxy = proxy_mode.tracer.create_proxy(
            "call_function", op, proxy_args, kwargs, name=op._name
        )

        out = op(
            cond_graph,
            body_graph,
            unspecialized_carried_inputs,
            additional_inputs,
            **kwargs,
        )
        return track_tensor_tree(
            out, out_proxy, constant=None, tracer=proxy_mode.tracer
        )

    return _trace_while_loop(
        mode,
        op,
        cond_fn,
        body_fn,
        carried_inputs,
        additional_inputs,
        mutated_arg_indices,
        num_effect_tokens,
    )


@while_loop_op.py_impl(FakeTensorMode)
def while_loop_fake_tensor_mode(
    mode,
    cond_fn,
    body_fn,
    carried_inputs,
    additional_inputs,
    stack_output=False,
    mutated_arg_indices="",
    num_effect_tokens=0,
):
    with mode:
        # NOTE: [Handling unback symints in subgraph of while_loop]
        # The idea is that the scope of unbacked symints are limited to the subgraph.
        #
        # We're implementing the fake tensor mode of while_loop operator.
        # and we run body_fn once to get an fake output.
        # Let's first consider the case that unbacked symints are tensor shapes:
        #
        # Case 1:
        # if the unbacked symints is local to the subgraph e.g.
        #   def body_fn(it, x):
        #     nz = x.nonzero()
        #     return it+1. nz.sum()
        # we can just ignore the newly created unbacked symints because it has
        # no effect on the output of while_loop and it's tracked when we tracing.
        # the subgraph.
        #
        # Case 2:
        # if the unbacked symints are shape of output of while_loop e.g.
        #   def body_fn(it, x):
        #     nz = x.nonzero()
        #     return it+1, nz
        # This will fail the shape check because in each iteration, the carried_input's shape
        # must match the output shape as nz.shape contains newly allocated unbacked symint, this
        # won't match the carried_input's shape.
        #
        # Case 3:
        # if the unbacked symints are shape of carried_inputs e.g.
        #   nz = a.nonzero()
        #   body_fn(it, nz):
        #     return it+1. nz.sin() + 1,
        # There's no new unbacked symints allocated in subgraph, so we're safe.
        with mode.shape_env.ignore_fresh_unbacked_symbols():
            # body_fn return output with the same pytree and tensor meta data as carried_inputs
            # so we could just return the output after one iteration.
            body_outs = body_fn(*carried_inputs, *additional_inputs)
            check_meta_consistency(
                carried_inputs,
                body_outs,
                "carried_inputs",
                "body_output",
                include_contiguity=False,
            )

        if stack_output:
            n_iter = _create_unbacked_symint(mode, ignore_fresh_unbacked_symbols=False)
            if not all(isinstance(x, torch.Tensor) for x in carried_inputs):
                raise AssertionError(
                    f"all carried_inputs must be tensors for stack_output, got {[type(x) for x in carried_inputs]}"
                )
            fake_outputs = tuple(
                out.clone()
                .unsqueeze(0)
                .repeat((n_iter,) + tuple(1 for _ in range(out.dim())))
                for out in body_outs
            )
            return pytree.tree_map_only(
                (int, torch.SymInt),
                # For while_loop's unbacked symint output, we want them to be bound
                # to the proxy of while_loop's output.
                lambda _: _create_unbacked_symint(
                    mode, ignore_fresh_unbacked_symbols=False
                ),
                fake_outputs,
            )

        # See NOTE [unspecialize int carry with unbacked symints]
        return pytree.tree_map_only(
            (int, torch.SymInt),
            # For while_loop's unbacked symint output, we want them to be bound
            # to the proxy of while_loop's output.
            lambda _: _create_unbacked_symint(
                mode, ignore_fresh_unbacked_symbols=False
            ),
            body_outs,
        )


while_loop_op.py_impl(DispatchKey.Fake)(_fake_mode_handler(while_loop_fake_tensor_mode))


@while_loop_op.py_functionalize_impl
def while_loop_func(
    ctx,
    cond_fn,
    body_fn,
    carried_inputs,
    additional_inputs,
    stack_output=False,
    mutated_arg_indices="",
    num_effect_tokens=0,
):
    op = while_loop_stack_output_op if stack_output else while_loop_op
    _validate_num_effect_tokens(num_effect_tokens, len(carried_inputs))
    mode = ctx.mode if hasattr(ctx, "mode") else None

    def _restore_tokens(tokens):
        if mode is not None:
            mode._tokens.clear()
            mode._tokens.update(tokens)

    if num_effect_tokens and mode is not None:
        raise NotImplementedError(
            "Python re-functionalization of an effectful while_loop is unsupported"
        )
    if num_effect_tokens and mutated_arg_indices:
        raise NotImplementedError("while_loop effects with mutation are unsupported")

    unwrapped_carried_inputs = ctx.unwrap_tensors(carried_inputs)
    unwrapped_additional_inputs = ctx.unwrap_tensors(additional_inputs)
    unwrapped_inputs = unwrapped_carried_inputs + unwrapped_additional_inputs
    pre_dispatch = mode is not None and mode.pre_dispatch

    # For now, we only support auto-functionalization for while_loop when using python
    # functionalization mode
    if not stack_output and mode is not None:
        hop_instance = HopInstance.create(
            op,
            cond_fn,
            body_fn,
            carried_inputs,
            additional_inputs,
            mutated_arg_indices=mutated_arg_indices,
        )
        if can_auto_functionalize(hop_instance):
            # Auto-functionalization does not thread effect tokens, and Dynamo
            # allows input mutation in the loop under no_grad.
            with ctx.redispatch_to_next():
                cond_gm = _maybe_fake_tracing(cond_fn, unwrapped_inputs, pre_dispatch)
                body_gm = _maybe_fake_tracing(body_fn, unwrapped_inputs, pre_dispatch)
            if _graph_has_effects(cond_gm) or _graph_has_effects(body_gm):
                raise NotImplementedError(
                    "while_loop effects with mutation are unsupported"
                )
            return do_auto_functionalize_v2(
                mode,
                hop_instance,
                tuple(
                    pytree.tree_flatten(
                        (cond_fn, body_fn, carried_inputs, additional_inputs)
                    )[0]
                ),
                {},
            )

    with ctx.redispatch_to_next():
        functional_cond_fn = ctx.functionalize(_maybe_run_with_interpreter(cond_fn))
        functional_body_fn = ctx.functionalize(_maybe_run_with_interpreter(body_fn))
        checked_graphs = {}
        for fn, fn_name in [
            (cond_fn, "cond_fn"),
            (body_fn, "body_fn"),
        ]:
            checked_graphs[fn_name] = _check_alias_and_mutation(
                fn, unwrapped_inputs, fn_name, pre_dispatch
            )

        local_token = False
        body_has_effect = False
        # C++ and functorch functionalization run effectful ops as plain ops;
        # only Python functionalization threads effect tokens.
        if not num_effect_tokens and mode is not None:
            if _graph_has_effects(checked_graphs["cond_fn"]):
                raise NotImplementedError(
                    "effects in torch.while_loop cond_fn are not supported"
                )
            body_has_effect = _graph_has_effects(checked_graphs["body_fn"])
            if stack_output and body_has_effect:
                raise NotImplementedError(
                    "effects in torch.while_loop are not supported with autograd"
                )
            if body_has_effect and mutated_arg_indices:
                raise NotImplementedError(
                    "while_loop effects with mutation are unsupported"
                )
            if body_has_effect and torch.compiler.is_exporting():
                raise NotImplementedError(
                    "effects in while_loop are unsupported during export"
                )
            if body_has_effect and not _can_thread_ordered_token(ctx, mode):
                from torch._functorch import config

                # A parent HOP such as cond does not carry the loop's token.
                # Unlifting it would leave the outer graph with a spurious input.
                if config.unlift_effect_tokens:
                    raise NotImplementedError(
                        "effectful torch.while_loop inside another higher-order op "
                        "is unsupported when unlifting effect tokens"
                    )
                # Backends that keep tokens lifted can order effects within
                # the loop without capturing or replacing the parent's token.
                local_token = True
            # If no earlier effect created the ORDERED token, create it the way
            # handle_effects does.
            if (
                body_has_effect
                and not local_token
                and EffectType.ORDERED not in mode._tokens
            ):
                if not mode._allow_token_discovery:
                    raise NotImplementedError(
                        "while_loop body has an effect but no ORDERED token "
                        "was discovered for this trace"
                    )
                from torch._higher_order_ops.effects import new_token_tensor

                mode._tokens[EffectType.ORDERED] = new_token_tensor()

        active_mode = mode if body_has_effect else None
        if active_mode is not None:
            orig_functional_cond_fn = functional_cond_fn
            orig_functional_body_fn = functional_body_fn

            @functools.wraps(orig_functional_cond_fn)
            def functional_cond_fn(_token, *args):
                return orig_functional_cond_fn(*args)

            @functools.wraps(orig_functional_body_fn)
            def functional_body_fn(token, *args):
                saved_tokens = dict(active_mode._tokens)
                try:
                    _restore_tokens({EffectType.ORDERED: ctx.wrap_tensors((token,))[0]})
                    body_outs = orig_functional_body_fn(*args)
                    ordered_token = active_mode._tokens[EffectType.ORDERED]
                    token_out = ctx.unwrap_tensors((ordered_token,))[0]
                    return (token_out, *body_outs)
                finally:
                    _restore_tokens(saved_tokens)

        op_kwargs: dict[str, Any] = {}
        if not stack_output and mutated_arg_indices:
            op_kwargs["mutated_arg_indices"] = mutated_arg_indices
        if not stack_output and (num_effect_tokens or body_has_effect):
            op_kwargs["num_effect_tokens"] = 1

        loop_carried_inputs = unwrapped_carried_inputs
        if active_mode is not None:
            if local_token:
                token = torch.ops.prims._make_token.default()
            else:
                ordered_token = active_mode._tokens[EffectType.ORDERED]
                token = ctx.unwrap_tensors((ordered_token,))[0]
            loop_carried_inputs = (token, *loop_carried_inputs)
        ret = op(
            functional_cond_fn,
            functional_body_fn,
            loop_carried_inputs,
            unwrapped_additional_inputs,
            # pyrefly: ignore [bad-argument-type]
            **op_kwargs,
        )
        if active_mode is not None:
            if local_token:
                torch.ops.prims._sink_tokens.default([ret[0]])
            else:
                active_mode._tokens[EffectType.ORDERED] = ctx.wrap_tensors((ret[0],))[0]
            ret = ret[1:]
        return ctx.wrap_tensors(ret)


class WhileLoopStackOutputOp(HigherOrderOperator):
    """
    while_loop_stack_output is a variant of while_loop that returns a stack of outputs.
    Its semantic can be illurated using python code as:
    def while_loop_stack_output(cond_fn, body_fn, carried_inputs, additional_inputs):
        outs = []
        while cond_fn(*carried_inputs, *additional_inputs):
            out = body_fn(*carried_inputs, *additional_inputs)
            outs.append(out)
        return torch.stack(outs)

    It's useful for supporting autograd of while_loop.
    When the body never runs, each initial carry is cloned and unsqueezed
    to return a one-entry stack.
    """

    def __init__(self) -> None:
        super().__init__("while_loop_stack_output")

    def __call__(
        self,
        cond_fn: Callable,
        body_fn: Callable,
        carried_inputs: tuple[torch.Tensor | int | float | bool],
        additional_inputs: tuple[torch.Tensor | torch.SymInt | int, ...],
        /,
    ):
        if not isinstance(carried_inputs, (tuple, list)):
            raise RuntimeError(
                f"carried_inputs must be a tuple or list, got {type(carried_inputs)}"
            )
        if not isinstance(additional_inputs, (tuple, list)):
            raise RuntimeError(
                f"additional_inputs must be a tuple or list, got {type(additional_inputs)}"
            )

        validate_subgraph_args_types(carried_inputs)
        validate_subgraph_args_types(additional_inputs)
        # pyrefly: ignore [missing-attribute]
        return super().__call__(cond_fn, body_fn, carried_inputs, additional_inputs)


# Note [while_loop autograd]
# Consider wthe following while_loop that can be visualized as:
#           additional_inputs
#       ┌─────┬─────┼─────┬─────┐
#       |     |     |     |     |
#       ↓     ↓     ↓     ↓     ↓
# x ──→ y0 ─→ y1 ─→ y2 ─→ y3 ─→ y4
#
# The backward can be visualized as follows:
#
#             g_additional_inputs
#         ┌──────┬──────┼──────┬──────┐
#         |      |      |      |      |
#         |      |      |      |      |
# gx <── gy0 <─ gy1 <─ gy2 <─ gy3 <─ gy4
#
# We can compute gx using chain rule:
#
#     gx = gy0 * bw(y0, x),
#
# where gy0 denotes the gradient of loss with respect to y0, and bw(y0, x) denotes the gradient of y0 with
# respect to x. Note that bw can be computed from forward body_fn easily using torch.autograd.grad.
# We could substitute the unknowns gy0, gy1, ..., with chain rule until gy4:
#
#     gx = gy1 * bw(y1, y0) * bw(y0, x)
#        = gy2 * bw(y2, y1) * bw(y1, y0) * bw(y0, x)
#        = ...
#        = gy4 * bw(y4, y3) * bw(y3, y2) * bw(y2, y1) * bw(y1, y0) * bw(y0, x)
#
# since gy4 is the gradient of the final output, which is given as the backward input, we've got a formula
# to compute gx. A abbr for the formula is: gy4 * bw43210x
#
# In a similar way, we can compute g_additional_inputs using chain rule:
#
# g_additional_inputs = gy0 * bw(y0, addi) + gy1 * bw(y1, addi) + gy2 * bw(y2, addi) + ... + gy4 * bw(y4, addi)
#
# Notice that gy0 = gy4 * bw43210, gy1 = gy4 * bw4321 etc, we now also get a formula for g_additional_inputs.
#
# Implementation:
# The idea of implementation is to construct a while_loop to calculate both gx and g_additional_inputs.
# A zero-iteration forward stack contains one placeholder entry (the initial
# carries), so its length cannot distinguish zero iterations from one.
# Autograd adds a boolean carry initialized to False, sets it to True in the
# body, and passes the last stacked marker to the backward loop as body_ran.
# Specifically, we can implement the backward of while_loop with as follows:
#
# def cond_fn(idx, grad_carries, grad_additional_inputs, fw_inps, fw_additional_inputs, body_ran):
#     return (idx < fw_inps.size(0)) & body_ran
#
# def body_fn(idx, grad_carries, grad_additional_inputs, fw_inps, fw_additional_inputs, body_ran):
#     reversed_idx = fw_inps.size(0) - 1 - idx
#     next_grad_carry, next_grad_additional_inputs  = bw(fw_inps[reversed_idx], fw_additional_inputs, grad_carries)
#     return idx + 1, next_grad_carry, next_grad_additional_inputs + grad_additional_inputs
#
# idx = 0
# init_grad_carries = grads
# init_grad_additional_inputs = torch.zeros_like(g_additional_inputs)
# fw_inps = torch.cat([ctx.fw_carried_inputs, fw_outputs[:-1]])
# while_loop(cond_fn, body_fn, (idx, init_grad_carries, init_grad_additional_inputs), (fw_inps, fw_additional_inputs, body_ran))


class WhileLoopAutogradOp(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        cond_fn,
        body_fn,
        num_carried_inputs,
        num_additional_inputs,
        *carries_and_inputs,
    ):
        from torch._higher_order_ops.scan import split_into_chunks

        carries, additional_inputs = split_into_chunks(
            carries_and_inputs, [num_carried_inputs, num_additional_inputs]
        )

        run_cond = _maybe_run_with_interpreter(cond_fn)
        run_body = _maybe_run_with_interpreter(body_fn)

        # A zero-iteration stack contains the initial carries as a placeholder,
        # so its length alone cannot tell backward whether the body ran.
        def cond_with_marker(body_ran, *args):
            return run_cond(*args)

        def body_with_marker(body_ran, *args):
            return (torch.ones_like(body_ran), *run_body(*args))

        with torch._C._AutoDispatchBelowAutograd():
            body_ran, *fw_outputs = while_loop_stack_output_op(
                cond_with_marker,
                body_with_marker,
                (torch.zeros((), dtype=torch.bool), *carries),
                additional_inputs,
            )
        ctx.body_ran = body_ran[-1]

        if hasattr(ctx, "fw_cond_fn"):
            raise AssertionError("ctx already has fw_cond_fn attribute")
        if hasattr(ctx, "fw_body_fn"):
            raise AssertionError("ctx already has fw_body_fn attribute")
        if hasattr(ctx, "carries"):
            raise AssertionError("ctx already has carries attribute")
        if hasattr(ctx, "additional_inputs"):
            raise AssertionError("ctx already has additional_inputs attribute")
        if hasattr(ctx, "fw_outputs"):
            raise AssertionError("ctx already has fw_outputs attribute")
        ctx.fw_cond_fn = cond_fn
        ctx.fw_body_fn = body_fn
        ctx.carries = carries
        ctx.additional_inputs = additional_inputs
        ctx.fw_outputs = fw_outputs
        loop_count = None
        # pyrefly: ignore [bad-assignment]
        for out in fw_outputs:
            if isinstance(out, torch.Tensor):
                if loop_count is not None:
                    if out.size(0) != loop_count:
                        raise AssertionError(
                            f"inconsistent loop_count: expected {loop_count}, got {out.size(0)}"
                        )
                else:
                    loop_count = out.size(0)
        if loop_count is None:
            raise AssertionError(
                "loop_count must not be None after processing fw_outputs"
            )

        # Remove the loop_count from pending_fresh_unbacked_symbols
        # because it's not part of forward output and it's impossible
        # to bind it to a proxy in forward graph anyways.
        if (
            isinstance(loop_count, torch.SymInt)
            and (shape_env := loop_count.node.shape_env)
            and loop_count in shape_env.pending_fresh_unbacked_symbols
        ):
            shape_env.pending_fresh_unbacked_symbols.remove(loop_count)

        # Even when body function is not executed, we clone and unsqueeze the input
        # to avoid the aliasing, therefore loop_count is always >= 1
        torch._check(loop_count >= 1)
        # We snapshot the dispatch keys in forward for materializing the
        # the bw_graph in backward.
        ctx._fw_include_key_set = torch._C._dispatch_tls_local_include_set()
        ctx._fw_exclude_key_set = torch._C._dispatch_tls_local_exclude_set()
        if len(fw_outputs) <= 0:
            raise AssertionError("fw_outputs shouldn't be empty")
        # Only the last of the output fw_outputs need to be returned
        return tuple(ckp[-1] for ckp in fw_outputs)

    @staticmethod
    def backward(ctx, *grads):
        from torch._higher_order_ops.cond import create_bw_fn
        from torch._higher_order_ops.scan import split_into_chunks

        # set up single step bw fn
        bw_body_fn = create_bw_fn(ctx.fw_body_fn, ctx.carries + ctx.additional_inputs)
        # Note [Handle inputs that're not differentiable]
        # When a forward input is non-differentiable e.g. a symint or an integer tensor, their gradients
        # will be None. However, we don't want to return None in the subgraph because this complicates the
        # inductor codegen, where we need to do a non-uniform treatment for None and tensors.
        # So we set up masks and filter the None gradients so that only tensors are returned from each step.
        carries_tensor_masks = [
            bool(isinstance(t, torch.Tensor) and t.dtype.is_floating_point)
            for t in ctx.carries
        ]
        additional_inputs_tensor_masks = [
            bool(isinstance(t, torch.Tensor) and t.dtype.is_floating_point)
            for t in ctx.additional_inputs
        ]

        init_idx = torch.zeros((), dtype=torch.int64)
        # Autograd can pass view gradients. The generated backward while_loop
        # needs stable carry metadata across iterations, so canonicalize tensor
        # gradients before they become carries.
        init_grad_carries = tuple(
            grad.clone(memory_format=torch.contiguous_format)
            if isinstance(grad, torch.Tensor)
            else grad
            for grad in filter_with_masks(grads, carries_tensor_masks)  # type: ignore[arg-type]
        )
        init_grad_additional_inputs = tuple(
            torch.zeros_like(t)
            for need_keep, t in zip(
                additional_inputs_tensor_masks, ctx.additional_inputs
            )
            if need_keep
        )
        # We need to the forward inputs to each iteration to compute the backward
        # which is the concatenation of first iteration input i.e. ctx.carries and all iterations'
        # output except the last iteration.
        fw_carries = [
            torch.cat([carry.unsqueeze(0), carries[:-1]])
            for carry, carries in zip(ctx.carries, ctx.fw_outputs)
        ]
        for fw_carry, carry in zip(fw_carries, ctx.carries):
            fw_carry.requires_grad_(carry.requires_grad)

        _, spec = pytree.tree_flatten(
            (
                init_idx,
                init_grad_carries,
                init_grad_additional_inputs,
                ctx.fw_outputs,
                ctx.additional_inputs,
                ctx.body_ran,
            )
        )

        def cond_fn(*flat_args):
            (
                idx,
                grad_carries,
                grad_additional_inputs,
                fw_carries,
                additional_inputs,
                body_ran,
            ) = pytree.tree_unflatten(flat_args, spec)
            if not isinstance(fw_carries[0], torch.Tensor):
                raise AssertionError(
                    f"expected fw_carries[0] to be torch.Tensor, got {type(fw_carries[0])}"
                )
            return (idx < fw_carries[0].size(0)) & body_ran

        def body_fn(*flat_args):
            (
                idx,
                grad_carries,
                grad_additional_inputs,
                fw_carries,
                additional_inputs,
                _,
            ) = pytree.tree_unflatten(flat_args, spec)
            reversed_idx = fw_carries[0].size(0) - idx - 1
            selected_fw_carries = [
                ckp.select(0, reversed_idx.item()) for ckp in fw_carries
            ]
            cur_grad_carries, cur_grad_additional_inputs = split_into_chunks(
                bw_body_fn(*selected_fw_carries, *additional_inputs, *grad_carries),
                [len(ctx.carries), len(ctx.additional_inputs)],
            )
            if not all(isinstance(t, torch.Tensor) for t in cur_grad_carries):
                raise AssertionError(
                    f"all cur_grad_carries must be tensors, got {[type(t) for t in cur_grad_carries]}"
                )
            cur_grad_carries_tensors = filter_with_masks(
                cur_grad_carries, carries_tensor_masks
            )
            cur_grad_additional_inputs_tensors = filter_with_masks(
                cur_grad_additional_inputs, additional_inputs_tensor_masks
            )
            return (
                idx + 1,
                *cur_grad_carries_tensors,
                *(
                    cur_grad + grad
                    for cur_grad, grad in zip(
                        cur_grad_additional_inputs_tensors, grad_additional_inputs
                    )
                ),
            )

        args_single_step_bw = (
            init_idx,
            *init_grad_carries,
            *init_grad_additional_inputs,
            *fw_carries,
            *ctx.additional_inputs,
            ctx.body_ran,
        )

        cond_gm = materialize_as_graph(
            cond_fn,
            args_single_step_bw,
            ctx._fw_include_key_set,
            ctx._fw_exclude_key_set,
            force_enable_grad=True,
        )

        body_gm = materialize_as_graph(
            body_fn,
            args_single_step_bw,
            ctx._fw_include_key_set,
            ctx._fw_exclude_key_set,
            force_enable_grad=True,
        )

        # Keep the seq_nr of the bw subgraphs when the HOP re-traces them, so
        # backward nodes match their own forward node in copy_fwd_metadata_to_bw_nodes.
        with fx_traceback._preserve_node_seq_nr():
            bw_outs = while_loop_op(
                # pyrefly: ignore [bad-argument-type]
                cond_gm,
                # pyrefly: ignore [bad-argument-type]
                body_gm,
                # pyrefly: ignore [bad-argument-type]
                (
                    init_idx,
                    *init_grad_carries,
                    *init_grad_additional_inputs,
                ),
                (*fw_carries, *ctx.additional_inputs, ctx.body_ran),
            )
        _, final_grad_carries, final_grad_additional_inputs = split_into_chunks(
            bw_outs, [1, len(init_grad_carries), len(init_grad_additional_inputs)]
        )
        return (
            None,
            None,
            None,
            None,
            *fill_none_with_masks(final_grad_carries, carries_tensor_masks),
            *fill_none_with_masks(
                final_grad_additional_inputs, additional_inputs_tensor_masks
            ),
        )


while_loop_stack_output_op = WhileLoopStackOutputOp()

while_loop_stack_output_op.py_impl(DispatchKey.CompositeExplicitAutograd)(
    functools.partial(while_loop_dense, stack_output=True)
)

while_loop_stack_output_op.py_impl(ProxyTorchDispatchMode)(
    functools.partial(while_loop_tracing, stack_output=True)
)

while_loop_stack_output_op.py_impl(FakeTensorMode)(
    functools.partial(while_loop_fake_tensor_mode, stack_output=True)
)

while_loop_stack_output_op.py_impl(DispatchKey.Fake)(
    _fake_mode_handler(
        functools.partial(while_loop_fake_tensor_mode, stack_output=True)
    )
)

while_loop_stack_output_op.py_functionalize_impl(
    functools.partial(while_loop_func, stack_output=True)
)

while_loop_stack_output_op.py_autograd_impl(
    autograd_not_implemented(while_loop_stack_output_op, deferred_error=True)
)
