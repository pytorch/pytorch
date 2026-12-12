"""Paired lowering for guarded CPU training BatchNorm."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


_REDUCTION_DIMS = (0, 2, 3)


def _coordinates(input, anchor):
    return torch.where(anchor != 0, input - anchor, input)


def _statistics(input, eps):
    var, mean = torch.var_mean(input, dim=_REDUCTION_DIMS, correction=0, keepdim=True)
    return var, mean, torch.rsqrt(var + eps)


class _GuardedBatchNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, running_mean, running_var, weight, bias, momentum, eps):
        from torch._inductor.inductor_prims import checked_batch_norm_anchor

        # The anchor chooses a coordinate system. It is not a differentiated
        # statistic. All derivative consumers use the residual-domain mean.
        anchor = checked_batch_norm_anchor(input.detach())
        coords = _coordinates(input, anchor)
        var, mean, invstd = _statistics(coords, eps)
        output = (coords - mean) * invstd
        if weight is not None:
            output = output * weight[None, :, None, None]
        if bias is not None:
            output = output + bias[None, :, None, None]

        new_mean = new_var = None
        if running_mean is not None:
            absolute_mean = torch.where(anchor != 0, mean + anchor, mean).flatten()
            new_mean = momentum * absolute_mean + (1 - momentum) * running_mean
        if running_var is not None:
            count = input.numel() / input.shape[1]
            unbiased = var.flatten() * (count / (count - 1))
            new_var = momentum * unbiased + (1 - momentum) * running_var
        ctx.save_for_backward(input, anchor, weight, mean.flatten(), invstd.flatten())
        ctx.eps = eps
        ctx.mark_non_differentiable(*(out for out in (new_mean, new_var) if out is not None))
        return output, new_mean, new_var

    @staticmethod
    def backward(ctx, grad_output, _grad_mean, _grad_var):
        from torch._decomp.decompositions import native_batch_norm_backward

        input, anchor, weight, mean, invstd = ctx.saved_tensors
        coords = _coordinates(input, anchor)
        if torch.is_grad_enabled():
            _, mean, invstd = _statistics(coords, ctx.eps)
            mean, invstd = mean.flatten(), invstd.flatten()
        grad_input, grad_weight, grad_bias = native_batch_norm_backward(
            grad_output, coords, weight, None, None, mean, invstd, True, ctx.eps,
            [ctx.needs_input_grad[i] for i in (0, 3, 4)],
        )
        return grad_input, None, None, grad_weight, grad_bias, None, None


def _supported(input, running_mean, running_var, weight, bias, training, momentum, eps):
    if (
        not training or input.device.type != "cpu" or input.dtype != torch.float32
        or input.layout != torch.strided or input.ndim != 4
        or not all(size > 0 for size in input.shape)
        or not 1 < input.shape[0] * input.shape[2] * input.shape[3] <= 2**24
        or not math.isfinite(momentum) or not 0 <= momentum <= 1
        or not torch.finfo(torch.float32).tiny <= eps <= 1e20
    ):
        return False
    optional = (running_mean, running_var, weight, bias)
    if any(tensor is not None and (
        tensor.device != input.device or tensor.dtype != input.dtype
        or tensor.layout != torch.strided or tensor.shape != (input.shape[1],)
    ) for tensor in optional):
        return False
    for buffer, other_buffer in ((running_mean, running_var), (running_var, running_mean)):
        if buffer is not None and (
            buffer.requires_grad or not buffer.is_contiguous()
            or any(tensor is not None and torch._C._is_alias_of(buffer, tensor)
                   for tensor in (input, weight, bias, other_buffer))
        ):
            return False
    return True


def _batch_norm(
    input: Tensor, running_mean: Tensor | None, running_var: Tensor | None,
    weight: Tensor | None = None, bias: Tensor | None = None, training: bool = False,
    momentum: float = 0.1, eps: float = 1e-5,
):
    if not _supported(input, running_mean, running_var, weight, bias, training, momentum, eps):
        return F.batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps)
    output, mean, var = _GuardedBatchNorm.apply(
        input, running_mean, running_var, weight, bias, momentum, eps,
    )
    if running_mean is not None:
        running_mean.copy_(mean)
    if running_var is not None:
        running_var.copy_(var)
    return output


def rewrite_batch_norm(graph_module: torch.fx.GraphModule) -> None:
    # Run before AOTAutograd, where both consumers can still be bound to
    # the same private coordinates. Public ATen decompositions stay intact.
    changed = False
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target is F.batch_norm:
            node.target = _batch_norm
            changed = True
    if changed:
        graph_module.graph.lint()
        graph_module.recompile()
