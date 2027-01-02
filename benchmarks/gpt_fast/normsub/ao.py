"""Optional TorchAO integration. Keep packed weights fixed during each fit."""

from collections import Counter
from collections.abc import Callable, Iterable
from copy import deepcopy

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .core import (
    _check_no_kv_cache,
    _fit,
    _norm_weights,
    _storage_keys,
    _transfer,
    NormSubConfig,
)


class _Int4InputGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, bias, matrix):
        ctx.save_for_backward(matrix)
        return F.linear(x, packed, bias)

    @staticmethod
    def backward(ctx, grad):
        (matrix,) = ctx.saved_tensors
        return grad @ matrix, None, None, None


class _Int4CalibrationLinear(nn.Module):
    """Use the packed kernel for forward, its linear map for input gradients."""

    @torch.no_grad()
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        # Some packed layouts have neither a backward nor a dequantize method.
        # Probe basis vectors once, in chunks to avoid a full K x K identity.
        k = linear.in_features
        options = dict(dtype=self.weight.dtype, device=self.weight.device)
        weight = torch.empty((linear.out_features, k), **options)
        for start in range(0, k, 512):
            end = min(start + 512, k)
            basis = torch.zeros(end - start, k, **options)
            basis[:, start:end].fill_diagonal_(1)
            weight[:, start:end] = F.linear(basis, self.weight).T
        self.register_buffer("matrix", weight, persistent=False)

    def forward(self, x):
        return _Int4InputGrad.apply(x, self.weight, self.bias, self.matrix)


def _select(model, teacher, filter_fn, group_size):
    if group_size < 1:
        raise ValueError("Weight group size must be positive")
    layers = {}
    teacher_modules = {id(module) for module in teacher.modules()}
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        if filter_fn is not None and not filter_fn(layer, name):
            continue
        if type(layer) is not nn.Linear or type(layer.weight) is not nn.Parameter:
            raise TypeError(f"Expected an unpacked nn.Linear at {name}")
        if id(layer) in teacher_modules:
            raise ValueError(f"Shared linear at {name}; use independent models")
        if layer.in_features % group_size:
            raise ValueError(f"{name}: input size must be divisible by {group_size}")
        layers[name] = layer
    if not layers:
        raise ValueError("No linear layers selected")
    uses = Counter(
        key
        for _, p in model.named_parameters(remove_duplicate=False)
        for key in _storage_keys(p)
    )
    for name, layer in layers.items():
        if any(uses[key] > 1 for key in _storage_keys(layer.weight)):
            raise ValueError(
                f"Shared weight at {name}; exclude tied layers via filter_fn"
            )
    return layers


def calibrate_(
    model: nn.Module,
    config: NormSubConfig,
    calibration_data: Iterable[Tensor],
    *,
    teacher: nn.Module,
    norm_types: tuple[type[nn.Module], ...] = (nn.LayerNorm, nn.RMSNorm),
    filter_fn: Callable[[nn.Module, str], bool] | None = None,
) -> nn.Module:
    """Quantize an FP model and calibrate its normalization weights in place.

    Supports TorchAO INT8, INT4 and Intx weight-only configs on ordinary linear
    layers. Both models must be independent, in eval mode and return [B,T,V]
    logits on unpadded tokens. The teacher supplies targets, never PTQ weights.
    filter_fn(linear, qualified_name) selects layers to pack. No change is
    committed to model until all calibration steps have succeeded.
    """
    from torchao import quantization as ao

    if torch.is_inference_mode_enabled():
        raise RuntimeError("Run calibration outside torch.inference_mode()")
    if model is teacher or model.training or teacher.training:
        raise ValueError("Use independent student and teacher models in eval mode")
    _check_no_kv_cache(model, teacher)
    backend = config.quant_config
    if not isinstance(
        backend,
        (
            ao.Int4WeightOnlyConfig,
            ao.Int8WeightOnlyConfig,
            getattr(ao, "IntxWeightOnlyConfig", ()),
        ),
    ):
        raise TypeError(
            "quant_config must be a TorchAO INT4, INT8 or Intx weight-only config"
        )
    int4 = isinstance(backend, ao.Int4WeightOnlyConfig)
    group_size = getattr(backend, "group_size", None)
    if group_size is None:
        group_size = getattr(getattr(backend, "granularity", None), "group_size", 1)
    layers = _select(model, teacher, filter_fn, group_size)
    if int4 and hasattr(backend, "int4_packing_format"):
        if any(layer.weight.device.type == "cpu" for layer in layers.values()):
            raise ValueError(
                "CPU INT4 requires TorchAO's Int4CPULayout (tested on torchao 0.9). "
                "No fallback to INT8 is performed."
            )
    norms = _norm_weights(model, norm_types)
    # The handlers replace Linear weights. Share the original frozen parameters
    # read-only, copying the module structure and editable normalization weights.
    frozen = {id(p): p for n, p in model.named_parameters() if n not in norms}

    @torch.no_grad()
    def pack(scales=None):
        candidate = deepcopy(model, frozen.copy())
        if scales is not None:
            _transfer(candidate, scales, norm_types, teacher)
        ao.quantize_(candidate, backend, filter_fn=lambda mod, name: name in layers)
        if scales is not None:
            current = _norm_weights(candidate, norm_types)
            if current.keys() != scales.keys() or any(
                not torch.equal(current[name], value) for name, value in scales.items()
            ):
                raise RuntimeError("PTQ changed transferred normalization weights")
        weights = {}
        for name in layers:
            weight = candidate.get_submodule(name).weight
            if type(weight) in (nn.Parameter, Tensor) or weight.requires_grad:
                raise RuntimeError(f"TorchAO did not pack {name} into a frozen weight")
            weights[name] = weight
        return candidate, weights

    batches = iter(calibration_data)

    def fit(candidate, phase):
        if int4:
            for name in layers:
                layer = candidate.get_submodule(name)
                candidate.set_submodule(name, _Int4CalibrationLinear(layer).eval())
        return _fit(candidate, teacher, batches, config, norm_types, phase)

    candidate, packed = pack()
    if config.mode in ("pre", "full"):
        scales = fit(candidate, "pre")
        del candidate, packed
        candidate, packed = pack(scales)
    if config.mode in ("post", "full"):
        scales = fit(candidate, "post")
    del candidate
    _transfer(model, scales, norm_types, teacher)
    for name, layer in layers.items():
        layer.weight = packed[name]
    return model
