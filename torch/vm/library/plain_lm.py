"""The forward of a decoder-only language model of the transformers
library with a rotary embedding, as a function the engine captures whole.

``causal_lm_logits(model, input_ids, past_key_values)`` gives what

    model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True).logits

gives, for a cache that is handed in. It calls the model's OWN submodules
in the model's order (the token embedding, the library's function for the
causal mask, every decoder layer, the last normalization, the head) and
reads every weight, attribute and configuration value from the model on
every call. What it does not go through is what wraps those calls and
computes nothing: the output classes, the decorators around the two
forwards, and the context manager inside the rotary embedding, each of
which ends a region where the model is called as written. The rotary
tables are computed here from the embedding's own frequencies.

    from torch.vm.library import plain_lm
    def step(input_ids):
        return plain_lm.causal_lm_logits(model, input_ids, cache)[:, -1]
    fn = torch.vm(step)

``needs(model)`` says, one sentence each, what of this a model does not
have (``torch.vm.library.decode_step.plain`` raises with them). On a call at which
the wrapped forwards would do more than these calls (a hook on the model
or its decoder, sliding-window layers, gradient checkpointing, a rotary
embedding that is not of the default kind, autocast, no cache) the model
is called as written: the original stays the reference.
"""

import inspect
from typing import Any

import torch


try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None

LAYER_KEYWORDS = (
    "attention_mask",
    "position_embeddings",
    "position_ids",
    "past_key_values",
    "use_cache",
)


def _hooked(module: Any) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def rotary_tables(rotary: Any, like: torch.Tensor, positions: torch.Tensor) -> Any:
    """The cos and sin tables of a rotary embedding module for
    ``positions`` [batch, length], in the dtype of ``like``: the angle of
    position p and frequency f is p * f, in float32, and each table holds
    the angles twice along its last dimension. Where the module is not of
    the default kind, or autocast is on (the module turns it off around
    its arithmetic), the module is called."""
    if rotary.rope_type != "default" or torch.is_autocast_enabled(like.device.type):
        return rotary(like, positions)
    frequencies = rotary.inv_freq.to(device=like.device, dtype=torch.float32)
    angles = positions.to(torch.float32)[:, :, None] * frequencies[None, None, :]
    twice = torch.cat((angles, angles), dim=-1)
    scaling = rotary.attention_scaling
    return (twice.cos() * scaling).to(like.dtype), (twice.sin() * scaling).to(
        like.dtype
    )


def needs(model: Any) -> list[str]:
    """What ``causal_lm_logits`` needs of ``model`` that it does not have,
    one sentence each; empty where the function applies."""
    said = []
    base = getattr(model, "model", None)
    if not isinstance(base, torch.nn.Module):
        said.append(
            f"{type(model).__name__} has no decoder at `.model` (the function is for the pattern XForCausalLM -> XModel -> decoder layers)"
        )
        # What the model's own decoder lacks is said too.
        base = getattr(model, "base_model", None)
        if not isinstance(base, torch.nn.Module) or base is model:
            return said
    for name in ("embed_tokens", "layers", "norm", "rotary_emb"):
        if not isinstance(getattr(base, name, None), torch.nn.Module):
            said.append(
                f"its decoder ({type(base).__name__}) has no module `{name}` (the function calls embed_tokens, every module of layers and norm, and reads the frequencies of rotary_emb)"
            )
    if not isinstance(getattr(model, "lm_head", None), torch.nn.Module):
        said.append("it has no module `lm_head`")
    config = getattr(base, "config", None)
    if not isinstance(getattr(config, "num_hidden_layers", None), int):
        said.append("its decoder's config has no `num_hidden_layers`")
    if said:
        return said
    if create_causal_mask is None:
        said.append(
            "the installed transformers library has no `masking_utils.create_causal_mask` (the function calls it for the mask)"
        )
    rotary = base.rotary_emb
    if getattr(rotary, "rope_type", None) != "default":
        said.append(
            f"its rotary embedding is of the kind {getattr(rotary, 'rope_type', None)!r}, not 'default'"
        )
    elif not isinstance(getattr(rotary, "inv_freq", None), torch.Tensor):
        said.append("its rotary embedding has no frequencies at `inv_freq`")
    else:
        # The tables computed here against the module's own, bit for bit.
        device, dtype = rotary.inv_freq.device, base.embed_tokens.weight.dtype
        like = torch.zeros(2, 5, 1, device=device, dtype=dtype)
        positions = torch.arange(3, 8, device=device)[None].expand(2, -1)
        with torch.no_grad():
            ours, theirs = (
                rotary_tables(rotary, like, positions),
                rotary(like, positions),
            )
        if not all(torch.equal(a, b) for a, b in zip(ours, theirs)):
            said.append(
                "its rotary embedding gives other tables than cos and sin of position * inv_freq, each angle twice, times attention_scaling"
            )
    if len(base.layers) == 0:
        said.append("its decoder has no layers")
    else:
        taken = inspect.signature(base.layers[0].forward).parameters
        missing = [k for k in LAYER_KEYWORDS if k not in taken]
        if missing and not any(p.kind is p.VAR_KEYWORD for p in taken.values()):
            said.append(
                f"its decoder layers take no {', '.join(missing)} (the function calls a layer with {', '.join(LAYER_KEYWORDS)})"
            )
    if getattr(base, "has_sliding_layers", False):
        said.append(
            "it has sliding-window layers, which take another mask: the model is called as written"
        )
    return said


def causal_lm_logits(model: Any, input_ids: torch.Tensor, past_key_values: Any) -> Any:
    """The logits of ``model(input_ids=input_ids, past_key_values=
    past_key_values, use_cache=True)`` (see the module)."""
    base = model.model
    config = base.config
    as_written = (
        past_key_values is None
        or getattr(base, "has_sliding_layers", False)
        or getattr(base, "gradient_checkpointing", False)
        or _hooked(model)
        or _hooked(base)
    )
    if as_written:
        return model(
            input_ids=input_ids, past_key_values=past_key_values, use_cache=True
        ).logits
    hidden = base.embed_tokens(input_ids)
    seen = past_key_values.get_seq_length()
    positions = (torch.arange(hidden.shape[1], device=hidden.device) + seen)[None]
    mask = create_causal_mask(
        config=config,
        inputs_embeds=hidden,
        attention_mask=None,
        past_key_values=past_key_values,
        position_ids=positions,
    )
    tables = rotary_tables(base.rotary_emb, hidden, positions)
    layers = base.layers
    # By index: a slice of the layer list would be a new list on every call.
    for i in range(min(config.num_hidden_layers, len(layers))):
        hidden = layers[i](
            hidden,
            attention_mask=mask,
            position_embeddings=tables,
            position_ids=positions,
            past_key_values=past_key_values,
            use_cache=True,
        )
    return model.lm_head(base.norm(hidden))


CATALOG = [
    {
        "name": "torch.vm.library.plain_lm.causal_lm_logits",
        "needs": "the model's own code as the engine can capture it: the plain forward of a decoder-only language model with a rotary embedding",
        "knobs": {},
        "regime": "measured on an H100, a 28-layer model in bfloat16, 8 sequences: where it was written (an earlier engine) the model as written was 32 region runs a step under vm.FAST (about 1,400 tokens/s) and the plain forward one; on this engine both are one region run per call (2,263 and 2,260 operators; 2,328 and 2,330 us a step under vm.FAST; eager 34,971 us), and under decode_step's list the plain forward's step is 997 us where the model as written is 1,119 us",
        "guard": "needs(model) names what a model lacks (a decoder at .model with embed_tokens, layers, norm and a default rotary embedding whose tables it reproduces bit for bit, an lm_head); with a hook on the model or its decoder, sliding-window layers, gradient checkpointing, autocast or no cache, the call runs the model as written",
        "example": "library_decode plain_lm",
    }
]
