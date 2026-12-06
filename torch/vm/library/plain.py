"""GPT-2's forward for decoding with a cache, as plain calls of the model's
own submodules, and what the loop driver asks of that model family.

``gpt2_logits(model, tokens, cache, mask, positions)`` computes what
``model(input_ids=tokens, past_key_values=cache, attention_mask=mask,
position_ids=positions, use_cache=True).logits`` computes for a
``GPT2LMHeadModel`` of the transformers library (gpt2, distilgpt2, any
checkpoint of the architecture) and a prepared 4-D attention mask: the two
embeddings, the dropout, the model's own blocks with the cache, the final
normalization and the head are called in the model's order, and every
weight and attribute is read from the model on every call. What is left out
computes nothing: the output classes, the wrappers around the two forwards,
the warning about padding. A region then holds the whole forward, where the
model as it is written is cut at each of those.

    from torch.vm.library import plain
    logits = plain.gpt2_logits(model, tokens, cache, mask, positions)
    states = plain.gpt2_hidden(model, tokens, cache, mask, positions)
    logits = plain.gpt2_head(model, states)  # the two halves

Where leaving those out could change a result (a hook on the model or on its
transformer, cross attention, gradient checkpointing, a mask that is not
prepared, a cache of another kind) ``applies`` is False and the functions
return None: the caller calls the model itself.

``Gpt2()`` is the decoder of ``torch.vm.library.greedy.Greedy`` for these
models: the cache is the transformers library's ``StaticCache``, a step is
``gpt2_logits`` on one position, a prompt chunk is ``gpt2_hidden``, and
where the plain form does not apply the model is called as it is written.
``Gpt2(joint_cache=True)`` keeps a layer's keys and values in ONE tensor
([rows, heads, slots, 2, D]: a slot's key, then its value), so a layer's
update is one write where the library's layer makes two; what the model's
attention is handed are views of it (``joint_static_layer``).
"""

from typing import Any

import torch


__all__ = [
    "Gpt2",
    "applies",
    "gpt2_head",
    "gpt2_hidden",
    "gpt2_logits",
    "joint_static_layer",
]


CATALOG = [
    {
        "name": "torch.vm.library.plain.gpt2_logits",
        "needs": "the model's forward as one region: the model as it is written is cut at its output classes and the wrappers around its forwards",
        "knobs": {
            "keep": "an index tensor: the positions whose logits are wanted (None: all)",
        },
        "regime": "DistilGPT2 under the loop driver: 4 decode steps are ONE region of 1,113 operators and a prompt chunk one of 283, with 2,712 runs of the step region in 241 calls and no operator of the model outside a region",
        "guard": "returns None (the caller calls the model) for a model that is no GPT2LMHeadModel, hooks on the model or its transformer, cross attention, gradient checkpointing, embeddings on two devices, a mask that is not 4-D, a cache that is no plain Cache",
        "example": "library_greedy gpt2",
    },
    {
        "name": "torch.vm.library.plain.Gpt2",
        "needs": "what the loop driver asks of a model family, for GPT-2 models of the transformers library with a StaticCache",
        "knobs": {
            "joint_cache": "a layer's keys and values in one tensor (joint_static_layer): one write per update where the library's layer makes two (False)",
        },
        "regime": "DistilGPT2, 16 prompts of 32 tokens: the driver over this decoder returns the stock loop's sequences for 384 of 384 prompts of sizes it was built for and of sizes it was not (16 of 32 tokens, 11 of 24, 5 of 50)",
        "guard": "refuses (the driver runs the loop as written) a model in training mode, one without static-cache support, an encoder-decoder, an attention implementation other than sdpa or eager",
        "example": "library_greedy gpt2",
    },
]


def _hooked(module: torch.nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


_CLASSES: tuple[Any, ...] | None = None


def _classes() -> tuple[Any, ...]:
    """(GPT2LMHeadModel, Cache, EncoderDecoderCache) of the transformers
    library, imported at the first use (an import statement inside a
    function that a region runs through would cut the region); () where
    the library is not installed."""
    global _CLASSES
    if _CLASSES is None:
        try:
            from transformers import GPT2LMHeadModel
            from transformers.cache_utils import Cache, EncoderDecoderCache

            _CLASSES = (GPT2LMHeadModel, Cache, EncoderDecoderCache)
        except ImportError:
            _CLASSES = ()
    return _CLASSES


_JOINT: Any = None


def joint_static_layer() -> Any:
    """The transformers library's ``StaticLayer`` with the keys and the
    values of the layer in one tensor, ``both`` [rows, heads, slots, 2, D]:
    ``update`` writes the new keys and values with ONE ``index_copy_`` and
    hands out the keys and the values as views of what it wrote (``keys``
    and ``values`` are such views too). For layers whose keys and values
    have one size and dtype; made at the first use (the import)."""
    global _JOINT
    if _JOINT is not None:
        return _JOINT
    from transformers.cache_utils import StaticLayer

    class JointStaticLayer(StaticLayer):
        def lazy_initialization(self, key_states, value_states):
            if (
                key_states.shape != value_states.shape
                or key_states.dtype != value_states.dtype
            ):
                raise ValueError(
                    "a joint layer holds keys and values of one shape and dtype"
                )
            self.dtype, self.device = key_states.dtype, key_states.device
            self.batch_size, self.num_heads = key_states.shape[:2]
            self.k_head_dim = self.v_head_dim = key_states.shape[-1]
            shape = (
                self.batch_size,
                self.num_heads,
                self.max_cache_len,
                2,
                self.k_head_dim,
            )
            self.both = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.keys, self.values = self.both.select(3, 0), self.both.select(3, 1)
            self.cumulative_length = self.cumulative_length.to(self.device)
            self.is_initialized = True

        def update(self, key_states, value_states, *args, **kwargs):
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
            count = key_states.shape[-2]
            position = torch.arange(count, device=self.device) + self.cumulative_length
            self.cumulative_length.add_(count)
            pair = torch.cat((key_states.unsqueeze(3), value_states.unsqueeze(3)), 3)
            both = self.both.index_copy_(2, position, pair)
            return both.select(3, 0), both.select(3, 1)

    _JOINT = JointStaticLayer
    return _JOINT


def applies(model: Any, cache: Any, mask: Any) -> bool:
    """Whether the plain form computes what the model's forward computes."""
    classes = _CLASSES
    if not classes:
        return False
    GPT2LMHeadModel, Cache, EncoderDecoderCache = classes
    if not isinstance(model, GPT2LMHeadModel):
        return False
    body = model.transformer
    if body.config.add_cross_attention or body.gradient_checkpointing:
        return False
    if _hooked(model) or _hooked(body):
        return False
    if body.wte.weight.device != body.wpe.weight.device:
        return False
    if not isinstance(cache, Cache) or isinstance(cache, EncoderDecoderCache):
        return False
    return isinstance(mask, torch.Tensor) and mask.dim() == 4


def gpt2_hidden(model, tokens, cache, mask, positions):
    """The hidden states behind the last block (in front of the final
    normalization) for TOKENS behind CACHE, which is updated; None where
    the plain form does not apply."""
    if not applies(model, cache, mask):
        return None
    body = model.transformer
    x = body.drop(body.wte(tokens) + body.wpe(positions))
    layers = body.h
    for i in range(len(layers)):
        x = layers[i](x, cache, mask, None, None, True, position_ids=positions)
    return x


def gpt2_head(model, states):
    """The logits for hidden states that ``gpt2_hidden`` returned."""
    return model.lm_head(model.transformer.ln_f(states))


def gpt2_logits(model, tokens, cache, mask, positions, keep=None):
    """The logits for TOKENS behind CACHE (which is updated), for the
    positions KEEP of the input (None: all); None where the plain form does
    not apply."""
    states = gpt2_hidden(model, tokens, cache, mask, positions)
    if states is None:
        return None
    if keep is not None:
        states = states[:, keep, :]
    return gpt2_head(model, states)


def _stock(model, prompts, stop_ids, max_new_tokens, pad_id):
    """Greedy decoding with early exit as it is usually written for a
    causal language model of the transformers library: a sequence that
    produces a stop token leaves the batch, and the cache with it."""
    batch, device = prompts.shape[0], prompts.device
    tokens = torch.full(
        (batch, max_new_tokens), pad_id, dtype=torch.long, device=device
    )
    lengths = torch.zeros(batch, dtype=torch.long, device=device)
    rows = torch.arange(batch, device=device)
    out = model(input_ids=prompts, use_cache=True)
    for t in range(max_new_tokens):
        token = out.logits[:, -1].argmax(-1)
        tokens[rows, t] = token
        lengths[rows] = t + 1
        keep = (~torch.isin(token, stop_ids)).nonzero().squeeze(-1)
        if t + 1 == max_new_tokens or keep.numel() == 0:
            break
        cache = out.past_key_values
        if keep.numel() != rows.numel():
            rows, token = rows[keep], token[keep]
            cache.batch_select_indices(keep)
        out = model(input_ids=token[:, None], past_key_values=cache, use_cache=True)
    return tokens, lengths


class Gpt2:
    """The decoder of ``torch.vm.library.greedy.Greedy`` for GPT-2 models
    of the transformers library. ``joint_cache``: a layer's keys and values
    in one tensor (``joint_static_layer``)."""

    def __init__(self, joint_cache: bool = False) -> None:
        self.joint_cache = bool(joint_cache)

    def refuses(self, model: Any) -> str | None:
        if not _classes():
            return "the transformers library is not installed"
        config = getattr(model, "config", None)
        kind = getattr(config, "_attn_implementation", None)
        if config is None or kind not in ("sdpa", "eager"):
            return "the model has no attention implementation with a mask format known here"
        if model.training:
            return "the model is in training mode"
        if getattr(config, "is_encoder_decoder", False):
            return "the model is an encoder-decoder"
        if not getattr(model, "_can_compile_fullgraph", True):
            return "the model does not take a static cache"
        return None

    def limit(self, model: Any) -> int:
        return model.config.max_position_embeddings

    def dtype(self, model: Any) -> torch.dtype:
        return model.dtype

    def _mask(self, model: Any, allowed: torch.Tensor) -> torch.Tensor:
        """ALLOWED (bool, [rows, 1, queries, slots]) in the format the
        model's attention implementation takes as a prepared mask."""
        if model.config._attn_implementation == "eager":
            low = torch.finfo(model.dtype).min
            zero = torch.zeros((), dtype=model.dtype, device=allowed.device)
            return torch.where(allowed, zero, low)
        return allowed

    def cache(self, model: Any, rows: int, slots: int, device: Any) -> Any:
        from transformers import StaticCache

        cache = StaticCache(config=model.config, max_cache_len=slots)
        if self.joint_cache:
            joint = joint_static_layer()
            if any(type(layer).__name__ != "StaticLayer" for layer in cache.layers):
                raise RuntimeError("the model's cache has no static layout")
            cache.layers = [
                joint(max_cache_len=layer.max_cache_len) for layer in cache.layers
            ]
        # One pass of the model as it is written: the library allocates the
        # cache's tensors at its first update.
        tokens = torch.zeros(rows, 1, dtype=torch.long, device=device)
        allowed = torch.ones(rows, 1, 1, slots, dtype=torch.bool, device=device)
        model(
            input_ids=tokens,
            past_key_values=cache,
            attention_mask=self._mask(model, allowed),
            position_ids=tokens,
            use_cache=True,
        )
        wanted = "JointStaticLayer" if self.joint_cache else "StaticLayer"
        if any(type(layer).__name__ != wanted for layer in cache.layers):
            raise RuntimeError("the model's cache has no static layout")
        return cache

    def tensors(self, cache: Any) -> list[torch.Tensor]:
        if self.joint_cache:
            return [layer.both for layer in cache.layers]
        return [t for layer in cache.layers for t in (layer.keys, layer.values)]

    def seek(self, cache: Any, position: torch.Tensor) -> None:
        for layer in cache.layers:
            layer.cumulative_length.copy_(position)

    def blocks(self, model, tokens, cache, allowed, positions) -> None:
        mask = self._mask(model, allowed)
        if gpt2_hidden(model, tokens, cache, mask, positions) is None:
            model(
                input_ids=tokens,
                past_key_values=cache,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
            )

    def logits(self, model, tokens, cache, allowed, positions) -> torch.Tensor:
        mask = self._mask(model, allowed)
        logits = gpt2_logits(model, tokens, cache, mask, positions)
        if logits is None:
            logits = model(
                input_ids=tokens,
                past_key_values=cache,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
            ).logits
        return logits[:, -1]

    def chunk_logits(self, model, tokens, cache, allowed, positions, at):
        mask = self._mask(model, allowed)
        states = gpt2_hidden(model, tokens, cache, mask, positions)
        if states is None:
            logits = model(
                input_ids=tokens,
                past_key_values=cache,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
            ).logits
            return logits.index_select(1, at.reshape(1))[:, 0]
        return gpt2_head(model, states.index_select(1, at.reshape(1)))[:, 0]

    def stock(self, model, prompts, stop_ids, max_new_tokens, pad_id):
        return _stock(model, prompts, stop_ids, max_new_tokens, pad_id)
