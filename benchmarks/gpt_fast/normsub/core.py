"""NormSub calibration for fixed, differentiable weight-only models."""

import math
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils._python_dispatch import is_traceable_wrapper_subclass


@dataclass(frozen=True)
class NormSubConfig:
    """Calibration schedule. Explicit phase budgets override the steps shorthand."""

    mode: Literal["pre", "post", "full"] = "post"
    steps: int = 200
    lr: float = 5e-4
    quant_config: object | None = None
    pre_steps: int | None = None
    post_steps: int | None = None

    def __post_init__(self):
        if self.mode not in ("pre", "post", "full"):
            raise ValueError(f"Unknown NormSub mode: {self.mode}")
        for name in ("steps", "pre_steps", "post_steps"):
            value = getattr(self, name)
            if name != "steps" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")


def _check_no_kv_cache(*models):
    # A cache built before packing or changing the norms is no longer valid.
    for model in models:
        if any(
            isinstance(getattr(m, "kv_cache", None), nn.Module) for m in model.modules()
        ):
            raise ValueError("Quantize and calibrate before setting up the KV cache")


def _norm_weights(model, norm_types):
    weights = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, norm_types):
            continue
        weight = mod.weight
        if weight is not None:
            if not weight.is_floating_point():
                raise ValueError(f"Expected floating point norm weight at {name}")
            weights[f"{name}.weight" if name else "weight"] = weight
    if not weights:
        raise ValueError("No normalization weights found; check norm_types")
    return weights


@torch.enable_grad()
def _fit(
    model: nn.Module,
    teacher: nn.Module,
    batches: Iterator[Tensor],
    config: NormSubConfig,
    norm_types: tuple[type[nn.Module], ...],
    phase: Literal["pre", "post"],
) -> dict[str, Tensor]:
    if model.training or teacher.training:
        raise ValueError("Call eval() on both student and teacher before calibration")
    weights = _norm_weights(model, norm_types)
    # Keep optimizer state in float32, even for bfloat16 inference weights.
    master = {
        name: w.detach().to(torch.float32, copy=True).requires_grad_()
        for name, w in weights.items()
    }
    frozen = {name: p.detach() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(master.values(), lr=config.lr, weight_decay=0.0)
    steps = config.pre_steps if phase == "pre" else config.post_steps
    for _ in range(steps or config.steps):
        tokens = next(batches, None)
        if tokens is None:
            raise ValueError("Insufficient calibration batches for the requested steps")
        if (
            tokens.dtype != torch.long
            or tokens.ndim != 2
            or tokens.size(0) == 0
            or tokens.size(1) < 2
        ):
            raise ValueError("Expected int64 IDs [batch, sequence] with sequence >= 2")
        with torch.no_grad():
            target = teacher(tokens)[:, :-1].float()

        optimizer.zero_grad(set_to_none=True)
        params = {name: value.to(weights[name]) for name, value in master.items()}
        logits = torch.func.functional_call(model, frozen | params, (tokens,))
        logits = logits[:, :-1].float()
        if target.shape != logits.shape or logits.shape[:-1] != tokens[:, 1:].shape:
            raise ValueError("Expected matching [batch, sequence, vocab] logits")
        ce = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
        kl = (
            F.kl_div(logits.log_softmax(-1), target.softmax(-1), reduction="sum")
            / tokens[:, 1:].numel()
        )
        loss = ce + kl
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite NormSub loss")
        if not loss.requires_grad:
            raise RuntimeError("The student must support gradients through its inputs")
        loss.backward()
        if any(p.grad is None for p in master.values()):
            raise RuntimeError("Missing gradient for a normalization weight")
        nn.utils.clip_grad_norm_(master.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        del target, logits, ce, kl, loss
    return {name: p.detach().to(weights[name]) for name, p in master.items()}


def _storage_keys(tensor):
    # A wrapper may have no storage of its own. Its scales or codes can still
    # alias a normalization weight, so check every component, including views.
    if is_traceable_wrapper_subclass(tensor):
        names, _ = tensor.__tensor_flatten__()
        for name in names:
            yield from _storage_keys(getattr(tensor, name))
    else:
        storage = tensor.untyped_storage()
        yield storage.device, storage.data_ptr()


@torch.no_grad()
def _transfer(model, values, norm_types, teacher):
    weights = _norm_weights(model, norm_types)
    if weights.keys() != values.keys():
        raise ValueError("Normalization weight names differ between models")
    # A PTQ state_dict may still reference the original floating point tensors.
    protected = {key for p in teacher.parameters() for key in _storage_keys(p)}
    for module in (teacher, model):
        for buffer in module.buffers():
            protected.update(_storage_keys(buffer))
    for name, p in model.named_parameters(remove_duplicate=False):
        if name not in weights:
            protected.update(_storage_keys(p))
    converted = {}
    for name, w in weights.items():
        if w.is_inference() or torch._debug_has_internal_overlap(w) == 1:
            raise ValueError(f"Expected a writable, non-overlapping weight at {name}")
        keys = set(_storage_keys(w))
        if not keys.isdisjoint(protected):
            raise ValueError(f"Shared storage for {name}; use independent models")
        protected.update(keys)
        value = values[name].to(w)
        if w.shape != value.shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid calibration value for {name}")
        converted[name] = value
    for name, w in weights.items():
        w.copy_(converted[name])


def apply_normsub(
    model: nn.Module,
    teacher: nn.Module,
    calibration_data: Iterable[Tensor],
    config: NormSubConfig = NormSubConfig(),
    *,
    quantize: Callable[[nn.Module], nn.Module] | None = None,
    norm_types: tuple[type[nn.Module], ...] = (nn.LayerNorm, nn.RMSNorm),
) -> nn.Module:
    """Calibrate normalization scales using next-token CE and teacher KL.

    Both eval-mode models take unpadded token IDs and return [B, T, V] logits.
    The student must support input gradients. Pass custom RMSNorm classes in
    norm_types. The teacher and student must not share normalization storage.

    Post updates only the student's norm weights in place. Pre fits a proxy
    without mutating it, transfers its scales to a fresh copy of the teacher,
    and calls quantize on that copy. Full also runs Post on the returned model
    with a new optimizer and the next batches. This low-level entry point
    assumes the floating-point teacher is also the original PTQ source.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Run calibration outside torch.inference_mode()")
    if config.quant_config is not None:
        raise ValueError("Use calibrate_ for a TorchAO quant_config")
    _check_no_kv_cache(model, teacher)
    batches = iter(calibration_data)
    if config.mode in ("pre", "full"):
        if quantize is None:
            raise ValueError("Pre and Full require a quantize callback")
        values = _fit(model, teacher, batches, config, norm_types, "pre")
        original = deepcopy(teacher)
        _transfer(original, values, norm_types, teacher)
        model = quantize(original)
        del original
        if model is teacher:
            raise ValueError("quantize must return an independent student")
    if config.mode in ("post", "full"):
        values = _fit(model, teacher, batches, config, norm_types, "post")
        _transfer(model, values, norm_types, teacher)
    return model
