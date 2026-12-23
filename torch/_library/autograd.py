# mypy: allow-untyped-defs
import dataclasses
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from torch import _C, _ops, autograd, Tensor
from torch.utils import _pytree

from . import utils


class InfoProtocol(Protocol):
    _backward_fn: Callable | None
    _setup_context_fn: Callable | None


@dataclasses.dataclass
class Info:
    _backward_fn: Callable | None
    _setup_context_fn: Callable | None


class _ForwardInputs(threading.local):
    """What a custom op's autograd kernel passes its autograd.Function's
    forward besides the op's arguments: the dispatch keyset and the
    keyword-only arguments. Passing them to apply would make them inputs of the
    autograd.Function, which backward would then have to hide. A stack because
    the code between the push and forward can call custom ops itself; they
    push and pop their own entries before forward pops this one.

    This relies on apply calling forward at most once per push, synchronously
    on the pushing thread. That holds while the autograd.Function has no
    setup_context staticmethod: under torch.func transforms apply then raises
    before forward instead of running functorch's Python code in between."""

    def __init__(self) -> None:
        self.stack: list[tuple[type, _C.DispatchKeySet, dict[str, Any]]] = []


_forward_inputs = _ForwardInputs()


def make_autograd_impl(op: _ops.OpOverload, info: InfoProtocol) -> Callable:
    name: str = f"GeneratedBackwardFor_{op._namespace}_{op._opname}_{op._overloadname}"

    schema = op._schema
    # Cache schema.arguments once: each access builds new Argument objects.
    arguments = schema.arguments
    is_out_op = utils.is_out(op)
    positional_defaults = tuple(a.default_value for a in arguments if not a.kwarg_only)
    kwarg_only_defaults = {a.name: a.default_value for a in arguments if a.kwarg_only}
    num_positional_args = len(positional_defaults)
    has_kwarg_only_args = bool(kwarg_only_defaults)
    has_tensorlist_like_args = any(
        utils.is_tensorlist_like_type(a.type) for a in (*arguments, *schema.returns)
    )
    # A list default is mutable, so each call must get its own via fill_defaults.
    has_list_default = any(
        isinstance(d, list)
        for d in (*positional_defaults, *kwarg_only_defaults.values())
    )

    def redispatch_no_grad(keyset, args, kwargs):
        pyobj_dispatcher = op._pyobj_dispatcher
        if pyobj_dispatcher is not None:
            return pyobj_dispatcher.redispatch_below_autograd(keyset, *args, **kwargs)
        with _C._AutoDispatchBelowAutograd():
            return op.redispatch(keyset & _C._after_autograd_keyset, *args, **kwargs)

    def forward(ctx, *args):
        stack = _forward_inputs.stack
        if not stack or stack[-1][0] is not Generated:
            raise RuntimeError(
                f"Unexpected call to {op}'s autograd Function.forward without "
                "a matching autograd dispatch"
            )
        _, keyset, kwargs = stack.pop()
        with _C._AutoDispatchBelowAutograd():
            pyobj_dispatcher = op._pyobj_dispatcher
            if pyobj_dispatcher is not None:
                result = pyobj_dispatcher.redispatch_below_autograd(
                    keyset, *args, **kwargs
                )
            else:
                result = op.redispatch(
                    keyset & _C._after_autograd_keyset, *args, **kwargs
                )
            if info._setup_context_fn:
                # The Dispatcher will remove args that are equal to their default
                # values from (args, kwargs). We're going to add it back so that
                # the user can access them.
                #
                # This is OK to do: The Dispatcher removed the args for serialization
                # FC/BC reasons (that is, a graph will not store args that are equal
                # to their default values), but that doesn't matter here. If the user
                # adds a new default arg, then they must update
                # their setup_context (along with the rest of their operator
                # registrations)
                if has_list_default:
                    args, kwargs = utils.fill_defaults(schema, args, kwargs)
                else:
                    args = (*args, *positional_defaults[len(args) :])
                    # kwargs only holds kwarg-only arguments: the Dispatcher
                    # passes every other one positionally.
                    if has_kwarg_only_args:
                        kwargs = {**kwarg_only_defaults, **kwargs}

                if has_kwarg_only_args:
                    info._setup_context_fn(
                        ctx=ctx, inputs=args, keyword_only_inputs=kwargs, output=result
                    )
                else:
                    info._setup_context_fn(ctx=ctx, inputs=args, output=result)
            return result

    def backward(ctx, *grads):
        if info._backward_fn:
            num_actual_inputs = len(ctx.needs_input_grad)
            result = info._backward_fn(ctx, *grads)
            valid_return_counts = {num_actual_inputs, num_positional_args}
            actual = len(result) if isinstance(result, tuple) else 1
            if actual not in valid_return_counts:
                expected = (
                    str(num_actual_inputs)
                    if num_actual_inputs == num_positional_args
                    else f"{num_actual_inputs} or {num_positional_args}"
                )
                raise RuntimeError(
                    f"The backward formula for {op} returned an incorrect "
                    f"number of gradients (expected {expected}, got {actual}). "
                    f"Expected one gradient for each forward input, or for "
                    f"each positional input to the operator. Use None for "
                    f"inputs that do not require a gradient."
                )
            if isinstance(result, tuple):
                extra_grads = result[num_actual_inputs:]
                if any(grad is not None for grad in extra_grads):
                    raise RuntimeError(
                        f"The backward formula for {op} returned a non-None "
                        f"gradient for an input that was not passed to the "
                        f"operator. Defaulted inputs that were not passed "
                        f"through autograd must return None."
                    )
                if has_tensorlist_like_args:
                    result = result[:num_actual_inputs]
            return result
        raise RuntimeError(
            f"Trying to backward through {op} but no autograd "
            f"formula was registered. "
            f"Please use register_autograd to add one."
        )

    Generated = type(
        name,
        (autograd.Function,),
        {
            "forward": staticmethod(forward),
            "backward": staticmethod(backward),
        },
    )

    if has_tensorlist_like_args:
        Generated = supports_tensorlist(Generated)

    # The dispatcher passes any keyword-only-args as kwargs and the
    # rest of the args (even if specified as kwargs) as args.
    def autograd_impl(keyset, *args, **keyword_only_args):
        if is_out_op:
            if _C.is_grad_enabled() and _C._any_requires_grad(
                *args, **keyword_only_args
            ):
                raise RuntimeError(
                    f"{op._opname}(): functions with out=... arguments don't "
                    "support automatic differentiation, but one of the arguments "
                    "requires grad."
                )
            return redispatch_no_grad(keyset, args, keyword_only_args)

        # For a custom_op, the dispatcher usually takes the no-grad branch
        # itself, without calling this; see Note [Skipping custom_op's Autograd
        # kernel] in torch/csrc/utils/python_dispatch.cpp.
        if _C.is_grad_enabled() and _C._any_requires_grad(*args):
            stack = _forward_inputs.stack
            entry = (Generated, keyset, keyword_only_args)
            try:
                stack.append(entry)
                result = Generated.apply(*args)  # type: ignore[attr-defined]
            finally:
                # forward pops the entry. If apply raised before forward ran,
                # remove it so no other forward can take it.
                if stack and stack[-1] is entry:
                    stack.pop()
        else:
            result = redispatch_no_grad(keyset, args, keyword_only_args)
        return result

    return autograd_impl


def supports_tensorlist(cls: Any) -> Any:
    """Allows a given autograd.Function class to support List[Tensor] inputs/outputs.

    Regular autograd.Function has a constraint that it only directly supports autograd for
    Tensors. Applying @supports_tensorlist enables an autograd.Function to support
    autograd for List[Tensor] inputs and outputs.
    """
    orig_forward = cls.forward
    orig_backward = cls.backward
    orig_apply = cls.apply

    @dataclass
    class TensorListMetadata:
        input_spec: _pytree.TreeSpec
        output_spec: _pytree.TreeSpec | None = None
        result_is_tuple: bool | None = None

    def new_forward(ctx, *args):
        metadata = args[-1]
        args = args[:-1]
        if not isinstance(metadata, TensorListMetadata):
            raise NotImplementedError(
                "NYI: calling supports_tensorlist autograd.Function.forward directly. "
                "You should probably be calling .apply instead. "
                "Please file an issue if not."
            )
        args = _pytree.tree_unflatten(list(args), metadata.input_spec)
        result = orig_forward(ctx, *args)
        metadata.result_is_tuple = isinstance(result, tuple)
        if not metadata.result_is_tuple:
            result = (result,)
        flat_result, output_spec = _pytree.tree_flatten(result, not_list_of_tensor)
        metadata.output_spec = output_spec

        if hasattr(ctx, "_pt_metadata"):
            raise RuntimeError(
                "Please don't set ctx._pt_metadata; PyTorch uses it to store info"
            )
        ctx._pt_metadata = metadata

        return tuple(flat_result)

    def new_backward(ctx, *grads):
        if not hasattr(ctx, "_pt_metadata"):
            raise NotImplementedError(
                "NYI: calling supports_tensorlist autograd.Function.backward directly. "
                "This will automatically get called by PyTorch autograd. "
                "Please file an issue if you need this."
            )

        metadata = ctx._pt_metadata
        grads = _pytree.tree_unflatten(list(grads), metadata.output_spec)

        # If the user's input is ([x, y, z], w),
        # then needs_input_grad is (bool, bool, bool, bool, bool).
        # We need to
        # 1. get rid of the additional bool (which comes from the extra
        # `metadata input`)
        # 2. _pytree.tree_unflatten to get the right structure.
        prev_needs_input_grad = ctx.needs_input_grad
        try:
            ctx.needs_input_grad = _pytree.tree_unflatten(
                list(ctx.needs_input_grad[:-1]), metadata.input_spec
            )
            grad_inputs = orig_backward(ctx, *grads)
        finally:
            ctx.needs_input_grad = prev_needs_input_grad

        if not isinstance(grad_inputs, tuple):
            grad_inputs = (grad_inputs,)
        # Assume that any Nones in the backward are Tensors.
        # If the forward has an arg that is [1, 2, 3], the backward should
        # return None as the grad.
        # If the forward has an arg that is [tensor, tensor], the backward
        # may return [None, None], [grad, None], [None, grad], or [grad, grad].
        flat_grad_inputs, grad_inputs_spec = _pytree.tree_flatten(
            grad_inputs, not_list_of_optional_tensor
        )
        if grad_inputs_spec != metadata.input_spec:
            raise RuntimeError(
                f"Expected the return from backward to be of the same structure "
                f"as the inputs. Got: {grad_inputs_spec} (return from backward), "
                f"{metadata.input_spec} (inputs)"
            )
        return tuple(flat_grad_inputs + [None])

    def new_apply(*args):
        flat_args, input_spec = _pytree.tree_flatten(args, is_leaf=not_list_of_tensor)
        metadata = TensorListMetadata(input_spec)
        result = orig_apply(*flat_args, metadata)  # type: ignore[misc]
        if metadata.output_spec is None:
            raise AssertionError("metadata.output_spec must not be None")
        result = _pytree.tree_unflatten(list(result), metadata.output_spec)
        if not metadata.result_is_tuple:
            if not isinstance(result, tuple):
                raise AssertionError(f"result must be tuple, got {type(result)}")
            if len(result) != 1:
                raise AssertionError(
                    f"result tuple must have length 1, got {len(result)}"
                )
            return result[0]
        return result

    cls.forward = new_forward
    cls.backward = new_backward
    cls.apply = new_apply
    return cls


def not_list_of_tensor(tree):
    if isinstance(tree, tuple):
        return False
    if isinstance(tree, list):
        return any(not isinstance(l, Tensor) for l in tree)
    return True


def not_list_of_optional_tensor(tree):
    if isinstance(tree, tuple):
        return False
    if isinstance(tree, list):
        return any(l is not None and not isinstance(l, Tensor) for l in tree)
    return True
