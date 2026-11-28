# mypy: allow-untyped-defs
# mypy: disable-error-code=arg-type
"""Implementation of the Muon optimizer."""

import math
from collections.abc import Callable, MutableMapping, Sequence

import torch
from torch import Tensor
from torch.nn.parameter import is_lazy
from torch.nn.utils import parametrize

from .optimizer import (
    _disable_dynamo_if_unsupported,
    _functional_api_doc,
    _params_doc,
    _to_scalar,
    Optimizer,
    ParamsT,
)


__all__ = ["Muon", "muon", "param_groups_for_muon"]

# Constants from Keller Jordan's Muon post: https://kellerjordan.github.io/posts/muon/
# github permlink: https://github.com/KellerJordan/Muon/blob/f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd/muon.py#L16
EPS = 1e-7
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5


def _zeropower_via_newtonschulz(
    grad: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int, eps: float
) -> Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.

    Implementation reference: https://github.com/KellerJordan/Muon/blob/master/muon.py
    with suggestions by @jxbz, @leloykun, and @YouJiacheng.
    """
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if grad.ndim < 2:
        raise ValueError("Input tensor gradient must have ndim >= 2")
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    # Higher-rank tensors (e.g. conv filters) are flattened to [fan_out, fan_in].
    # Copying into a contiguous bf16 buffer first lets view() flatten without a
    # second copy for channels_last inputs.
    ortho_grad = grad.to(
        dtype=torch.bfloat16, memory_format=torch.contiguous_format, copy=True
    ).view(grad.size(0), -1)
    transpose = ortho_grad.size(0) > ortho_grad.size(1)
    if transpose:
        ortho_grad = ortho_grad.T
    # Ensure spectral norm is at most 1
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    # Perform the NS iterations
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if transpose:
        ortho_grad = ortho_grad.T
    return ortho_grad


def _adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    """Default learning rate adjustment used by Muon.

    For higher-rank tensors (e.g. Conv2d weights of shape ``[Cout, Cin, kH, kW]``)
    the adjustment is computed on the effective matrix ``[fan_out, fan_in]`` with
    ``fan_out = shape[0]`` and ``fan_in = prod(shape[1:])``.
    """
    A = param_shape[0]
    B = math.prod(param_shape[1:])

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        # pyrefly: ignore [no-matching-overload]
        adjusted_ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    elif adjust_lr_fn == "spectral_unclamped":
        adjusted_ratio = math.sqrt(A / B)
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


class Muon(Optimizer):
    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (DEFAULT_A, DEFAULT_B, DEFAULT_C),
        eps: float = EPS,
        ns_steps: int = DEFAULT_NS_STEPS,
        adjust_lr_fn: str | None = None,
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in [
            "original",
            "match_rms_adamw",
            "spectral_unclamped",
        ]:
            raise ValueError(
                f"Adjust learning rate function {adjust_lr_fn} is not supported"
            )

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(
                        f"Muon requires parameters with ndim >= 2 (matrix or tensor "
                        f"flattenable to a matrix); got shape {p.size()}"
                    )

    def _init_group(
        self,
        group: MutableMapping,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        muon_momentum_bufs: list[Tensor],
    ) -> bool:
        for p in group["params"]:
            if p.grad is None:
                continue

            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]

            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p.grad, memory_format=torch.preserve_format
                )
            muon_momentum_bufs.append(state["momentum_buffer"])

        return False  # has_complex

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]

            params_with_grad: list[Tensor] = []
            grads: list[Tensor] = []
            muon_momentum_bufs: list[Tensor] = []

            has_complex = self._init_group(
                group,
                params_with_grad,
                grads,
                muon_momentum_bufs,
            )

            muon(
                params_with_grad,
                grads,
                muon_momentum_bufs,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                eps=group["eps"],
                ns_steps=group["ns_steps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=has_complex,
            )
        return loss


Muon.__doc__ = (
    r"""Implements Muon algorithm.

    .. math::
       \begin{aligned}
            &\rule{110mm}{0.4pt} \\
            &\textbf{input}      : \gamma \text{ (lr)},\ \lambda \text{ (weight decay)},\
               \mu \text{ (momentum)},\ \textit{nesterov}\in\{True,False\},\\
            &\hspace{13mm}(a,b,c)\ \text{ (NS coefficients)},\
               \varepsilon \text{ (epsilon)},\ k \text{ (NS steps)},\
               \theta_0 \text{ (params)},\ f(\theta) \text{ (objective)} \\
            &\textbf{initialize} : B_0 \leftarrow 0 \text{ (momentum buffer)} \\[-1.ex]
            &\rule{110mm}{0.4pt} \\
            &\textbf{for}\ t=1\ \textbf{to}\ \ldots\ \textbf{do} \\[0.25ex]
            &\hspace{5mm} g_t \leftarrow \nabla_{\theta} f_t(\theta_{t-1}) \\[0.25ex]
            &\hspace{5mm} B_t \leftarrow \mu B_{t-1} + g_t \\[0.25ex]
            &\hspace{5mm} \widetilde{B}_t \leftarrow
                \begin{cases}
                   g_t + \mu B_t, & \text{if nesterov}=True \\
                   B_t,           & \text{if nesterov}=False
                \end{cases} \\[1.0ex]
            &\hspace{5mm} O_t \leftarrow \mathrm{NS}^{(a,b,c)}_{k}\!\big(\widetilde{B}_t;\ \varepsilon\big) \\[0.5ex]
            &\hspace{5mm} \theta_t \leftarrow \theta_{t-1} - \gamma\,\lambda\,\theta_{t-1}
               \quad\text{(decoupled weight decay)} \\[0.25ex]

            &\hspace{5mm} \gamma \leftarrow \mathrm{AdjustLR}\!\big(\gamma;\ \mathrm{shape}\!\big(\theta_t \big) \big) \\[0.25ex]
            &\hspace{5mm} \theta_t \leftarrow \theta_t - \gamma\, O_t \\
            &\rule{110mm}{0.4pt} \\[-1.ex]
            &\mathbf{return}\ \theta_t \\[-1.ex]
            &\rule{110mm}{0.4pt}s
       \end{aligned}

    Here, :math:`\mathrm{NS}^{(a,b,c)}_{k}(\cdot;\varepsilon)` denotes :math:`k` iterations of the
    Newton–Schulz orthogonalization operator parameterized by coefficients :math:`(a,b,c)`
    with numerical stabilization :math:`\varepsilon`.

    The purpose for :math:`\mathrm{AdjustLR}\!\big(\gamma;\ \mathrm{shape}\!\big(\theta_t \big) \big)`
    is to make the orthogonalized update scale consistently across rectangular matrices.

    Keller's original implementation scales the update by :math:`\sqrt{\max\!\left(1, \frac{A}{B}\right)}`,
    where :math:`A` and :math:`B` are dimensions of the matrix being optimized, which represent fan-out
    and fan-in for a Linear weight matrix.

    Moonshot's implementation focuses on matching :math:`RMS` of AdamW. The adjustment is computed as:
    :math:`\gamma \leftarrow {0.2}\gamma\,\sqrt{\max\!\left({A}, {B}\right)}`
    The method is adopted from `Muon is Scalable for LLM Training`_. Research
    results show that with this adjustment Muon can directly reuse the learning rate
    and weight decay tuned for AdamW.

    Jeremy Bernstein in `Deriving Muon`_ proposes a scaling condition on the spectral norm, which
    scales the update by :math:`\sqrt{\frac{A}{B}}`. This is similar to the Keller's "original"
    implementation but removes clamping down to 1.

    We provide these options for the learning rate adjustment: "original", which follows Keller's
    implementation, "match_rms_adamw", which refers to Moonshot's implementation, and "spectral_unclamped",
    which matches Bernstein's implementation. If `adjust_lr_fn` is not specified, the default is "original".

    For tensors with ``ndim > 2`` (e.g. Conv2d weights ``[Cout, Cin, kH, kW]``), Muon flattens
    all dimensions except the first into a 2D matrix ``[fan_out, fan_in]`` with
    ``fan_in = prod(shape[1:])`` before the Newton-Schulz iteration, then reshapes the update
    back to the parameter's original shape before applying. The learning rate adjustment uses
    the effective ``(fan_out, fan_in)`` pair. This assumes the first dimension is the output
    dimension, which does not hold for transposed-convolution weights
    (``[Cin, Cout / groups, *kernel]``); optimize those with a standard method instead.

    For further details regarding the algorithm we refer to `Muon: An optimizer for hidden layers in neural networks`_,
    `Muon is Scalable for LLM Training`_, and `Deriving Muon`_.
    """
    + rf"""
    Args:
        {_params_doc}. Note that Muon is an optimizer for matrix-shaped parameters (``ndim >= 2``)
            of neural network hidden layers. Higher-rank tensors such as conv filters are flattened
            internally (except transposed-conv weights, see above). Other parameters (biases,
            LayerNorm/BatchNorm scales, embeddings, and the final LM head) should be optimized by a
            standard method such as AdamW. The helper
            :func:`torch.optim.param_groups_for_muon` produces this partition when called with
            ``exclude_name_patterns=("embed", "lm_head")``.
        lr (float, Tensor, optional): learning rate (default: 1e-3).
        weight_decay (float, optional): weight decay (L2 penalty). (default: 0.1)
        momentum (float, optional): momentum factor (default: 0.95)
        nesterov (bool, optional): enables Nesterov momentum. Only applicable
            when momentum is non-zero
        ns_coefficients (tuple of three floats, optional): coefficients \(a,b,c\) for the
            Newton–Schulz orthogonalization polynomial (default: ({DEFAULT_A}, {DEFAULT_B}, {DEFAULT_C}))
        eps (float, optional): term added to the denominator for numerical stability. (default: {EPS})
        ns_steps (int, optional): number of Newton–Schulz iteration steps. (default: {DEFAULT_NS_STEPS})
        adjust_lr_fn (str, optional): function to adjust learning rate. One of "original", "match_rms_adamw", and "spectral_unclamped".
            If not specified, we will default to use "original". (default: None)

    Example:
        >>> # xdoctest: +SKIP
        >>> # Partition params using the conventional Muon split: matrix-shaped
        >>> # hidden-layer weights -> Muon; biases, norms, embeddings, lm_head -> AdamW.
        >>> muon_params, other_params = torch.optim.param_groups_for_muon(
        ...     model, exclude_name_patterns=("embed", "lm_head")
        ... )
        >>> optim_muon = torch.optim.Muon(
        ...     muon_params, lr=0.02, momentum=0.95
        ... )
        >>> optim_adamw = torch.optim.AdamW(
        ...     other_params, lr=3e-4, weight_decay=0.01
        ... )
        >>> optim_muon.zero_grad()
        >>> optim_adamw.zero_grad()
        >>> loss_fn(model(input), target).backward()
        >>> optim_muon.step()
        >>> optim_adamw.step()

    .. _Muon\: An optimizer for hidden layers in neural networks:
        https://kellerjordan.github.io/posts/muon/
    .. _Muon is Scalable for LLM Training:
        https://arxiv.org/pdf/2502.16982
    .. _Deriving Muon:
        https://jeremybernste.in/writing/deriving-muon

    """
)


def _single_tensor_muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
) -> None:
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim < 2:
            raise ValueError(
                f"Muon gradient must have ndim >= 2, got shape {grad.shape}"
            )

        buf = muon_momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf

        update = _zeropower_via_newtonschulz(
            update, ns_coefficients, ns_steps, eps
        ).reshape(param.shape)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


@_disable_dynamo_if_unsupported(single_tensor_fn=_single_tensor_muon)
def muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    foreach: bool | None = None,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
) -> None:
    if foreach is not None and foreach:
        raise RuntimeError("Foreach is not supported for Muon yet")

    func = _single_tensor_muon

    func(
        params,
        grads,
        muon_momentum_bufs,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_coefficients=ns_coefficients,
        ns_steps=ns_steps,
        eps=eps,
        adjust_lr_fn=adjust_lr_fn,
        has_complex=has_complex,
    )


muon.__doc__ = _functional_api_doc.format(optimizer="Muon")


def param_groups_for_muon(
    module: torch.nn.Module,
    *,
    exclude_name_patterns: Sequence[str] | None = None,
    exclude_predicate: Callable[[str, torch.nn.Parameter], bool] | None = None,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    r"""Partition module parameters into a Muon group and an other group.

    Muon is designed for hidden-layer matrix parameters. Parameters with
    ``ndim < 2`` (biases and typical 1D normalization scales) are always routed to
    ``other_params``. Token/position embeddings and the final LM head, although
    matrix-shaped, are conventionally
    trained with a standard optimizer such as AdamW (see Keller Jordan's Muon
    and `Building Parameter Groups`_ in Microsoft Dion); however, since naming
    conventions vary across models, this helper does **not** exclude them by
    default. Callers should pass ``exclude_name_patterns`` (typically
    ``("embed", "lm_head")``) explicitly to obtain that partition.

    A parameter is routed to ``other_params`` if any of the following holds:

    * ``p.ndim < 2`` — biases and 1D norm parameters lack matrix structure.
    * ``p`` is the weight of a transposed convolution, whose
      ``[Cin, Cout / groups, *kernel]`` layout does not match Muon's
      ``[fan_out, fan_in]`` flatten rule.
    * ``exclude_name_patterns`` is given and ``name`` contains any substring in it.
    * ``exclude_predicate(name, p)`` returns ``True`` (when provided).

    Otherwise it is routed to ``muon_params``. Parameters with
    ``requires_grad=False`` are skipped. Shared parameters are routed to
    ``other_params`` if any of their names matches an exclusion.

    Routing is based on shape and name only, not on module type: multi-dimensional
    normalization scales (e.g. ``LayerNorm((H, W))``), class tokens, or position
    embeddings whose names do not contain an excluded pattern are routed to
    ``muon_params``. Use ``exclude_name_patterns`` or ``exclude_predicate`` to
    exclude them. Lazy modules must be materialized (e.g. by a forward pass)
    before calling this helper.

    Args:
        module (torch.nn.Module): the model whose parameters are to be partitioned.
        exclude_name_patterns (Sequence[str], optional): fully-qualified parameter
            names containing any of these substrings are routed to ``other_params``.
            For the conventional Muon partition, pass ``("embed", "lm_head")`` (or
            the substrings matching your model's embedding / output head names).
            ``None`` and ``()`` both disable name-based exclusions. (default: None)
        exclude_predicate (Callable[[str, torch.nn.Parameter], bool], optional):
            additional user-supplied predicate. When it returns ``True`` for a
            parameter, that parameter is routed to ``other_params``.
            (default: None)

    Returns:
        A tuple ``(muon_params, other_params)`` of two lists of parameters.

    Example:
        >>> # xdoctest: +SKIP
        >>> # Conventional partition: exclude embeddings and lm_head from Muon.
        >>> muon_params, other_params = torch.optim.param_groups_for_muon(
        ...     model, exclude_name_patterns=("embed", "lm_head")
        ... )
        >>> optim_muon = torch.optim.Muon(muon_params, lr=0.02)
        >>> optim_adamw = torch.optim.AdamW(other_params, lr=3e-4)

    .. _Building Parameter Groups:
        https://github.com/microsoft/dion?tab=readme-ov-file#building-parameter-groups
    """
    if isinstance(exclude_name_patterns, str):
        raise TypeError(
            "exclude_name_patterns must be a sequence of strings (e.g. "
            f'("embed", "lm_head"), not a single string {exclude_name_patterns!r}; '
            "a bare str would be iterated character-by-character."
        )
    patterns: tuple[str, ...] = tuple(exclude_name_patterns or ())
    if not all(isinstance(pat, str) for pat in patterns):
        raise TypeError(
            f"exclude_name_patterns must contain only strings, got {patterns!r}"
        )
    transposed_conv_weights: set[Tensor] = set()
    for m in module.modules():
        if isinstance(m, torch.nn.modules.conv._ConvTransposeNd):
            if parametrize.is_parametrized(m, "weight"):
                transposed_conv_weights.update(
                    m.get_submodule("parametrizations.weight").parameters()
                )
            else:
                transposed_conv_weights.add(m.weight)
    excluded_by_param: dict[torch.nn.Parameter, bool] = {}
    for name, p in module.named_parameters(remove_duplicate=False):
        if is_lazy(p):
            raise ValueError(
                f"Parameter {name!r} is uninitialized; run a forward pass to "
                "materialize lazy modules before calling param_groups_for_muon"
            )
        if not p.requires_grad:
            continue
        excluded_by_param[p] = excluded_by_param.get(p, False) or (
            p.ndim < 2
            or p in transposed_conv_weights
            or any(pat in name for pat in patterns)
            or (exclude_predicate is not None and exclude_predicate(name, p))
        )
    muon_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for p, is_other in excluded_by_param.items():
        (other_params if is_other else muon_params).append(p)
    return muon_params, other_params
