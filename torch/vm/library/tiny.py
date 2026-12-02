"""A causal language model of a few blocks with a key-value cache of fixed
size, for the examples and the tests of this library: the smallest model the
loop driver (``torch.vm.library.greedy``) and the kernels for the rows that
run (``torch.vm.library.rows``) can be shown on, on the CPU, in a second.

``TinyLM(vocab, width, heads, layers, positions, additive)`` is the model: token and
position embeddings, pre-normalized blocks (an attention with one projection
for query, key and value and one behind it, an MLP of two products with a
GELU), a final normalization and a head. ``model(tokens)`` gives the logits
of every position; with a ``TinyCache`` the keys and values of the input's
positions are written into the cache's slots and the attention reads every
slot ``allowed`` lets through.

``TinyDecoder()`` is what the loop driver asks of a model family (see
``torch.vm.library.greedy``); ``stock_greedy`` is the loop as it is usually
written, the reference of the examples: the whole text so far goes through
the model at every step, and a sequence that produced a stop token leaves
the batch.

    from torch.vm.library import greedy, tiny
    model = tiny.TinyLM().eval()
    decode = greedy.Greedy(model, stops, 12, 0, decoder=tiny.TinyDecoder())
    tokens, lengths = decode(prompts)  # what tiny.stock_greedy returns
"""

import math

import torch
import torch.nn.functional as F


__all__ = ["TinyCache", "TinyDecoder", "TinyLM", "stock_greedy"]


CATALOG = [
    {
        "name": "torch.vm.library.tiny.TinyLM",
        "needs": "a causal language model with a static cache that runs on the CPU in a second, to try a loop driver or a kernel pass on",
        "knobs": {
            "vocab": "the number of tokens (64)",
            "width": "the hidden size (32)",
            "heads": "attention heads; divides the width (2)",
            "layers": "blocks (2)",
            "positions": "the longest text (160)",
            "additive": "the attention written out with the mask added to the scores, as a model's own attention code has it (False)",
        },
        "regime": "2 blocks of width 32 on one CPU core: 40 decodes of up to 16 prompts to 12 new tokens under torch.vm with the kernels' pass, compiled and compared with the stock loop, in 17 s",
        "guard": "a width that the heads do not divide raises ValueError; positions past its limit make the loop driver run the stock loop",
        "example": "library_greedy stock",
    },
]


class _Linear(torch.nn.Module):
    """``x @ weight + bias`` for ``weight`` [inputs, outputs]."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(inputs, outputs) / math.sqrt(inputs)
        )
        self.bias = torch.nn.Parameter(torch.randn(outputs) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = torch.addmm(self.bias, x.reshape(-1, x.shape[-1]), self.weight)
        return flat.view(*x.shape[:-1], -1)


class _Block(torch.nn.Module):
    def __init__(self, width: int, heads: int, additive: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.additive = additive
        self.norm_1 = torch.nn.LayerNorm(width)
        self.qkv = _Linear(width, 3 * width)
        self.out = _Linear(width, width)
        self.norm_2 = torch.nn.LayerNorm(width)
        self.up = _Linear(width, 4 * width)
        self.down = _Linear(4 * width, width)

    def forward(self, x, keys=None, values=None, slots=None, allowed=None):
        rows, count, width = x.shape
        q, k, v = self.qkv(self.norm_1(x)).split(width, dim=2)
        q, k, v = (
            t.view(rows, count, self.heads, -1).transpose(1, 2) for t in (q, k, v)
        )
        if keys is not None:
            keys.index_copy_(2, slots, k)
            values.index_copy_(2, slots, v)
            k, v = keys, values
        if self.additive:
            # The attention written out as the operators of
            # scaled_dot_product_attention have it where no fused kernel
            # takes it: both operands scaled, the mask added to the scores.
            # A slot that is not allowed weighs 0 only while what it holds
            # is finite.
            factor = q.shape[-1] ** -0.25
            scores = (q * factor) @ (k.transpose(-2, -1) * factor)
            if allowed is not None:
                scores = scores + torch.where(allowed, 0.0, float("-inf"))
            mixed = scores.softmax(-1) @ v
        else:
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.out(mixed.transpose(1, 2).reshape(rows, count, width))
        return x + self.down(F.gelu(self.up(self.norm_2(x)), approximate="tanh"))


class TinyCache:
    """The keys and values of every block ([rows, heads, slots, width /
    heads]) and the slot the next input's first position goes to (a 0-d
    tensor, written in place)."""

    def __init__(self, model: "TinyLM", rows: int, slots: int) -> None:
        heads = model.blocks[0].heads
        like = model.tokens.weight
        size = (rows, heads, slots, like.shape[1] // heads)
        self.keys = [like.new_zeros(size) for _ in model.blocks]
        self.values = [like.new_zeros(size) for _ in model.blocks]
        self.position = torch.zeros((), dtype=torch.long, device=like.device)
        self.slots = slots


class TinyLM(torch.nn.Module):
    def __init__(
        self,
        vocab: int = 64,
        width: int = 32,
        heads: int = 2,
        layers: int = 2,
        positions: int = 160,
        additive: bool = False,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"heads ({heads}) does not divide width ({width})")
        self.tokens = torch.nn.Embedding(vocab, width)
        self.places = torch.nn.Embedding(positions, width)
        self.blocks = torch.nn.ModuleList(
            _Block(width, heads, additive) for _ in range(layers)
        )
        self.norm = torch.nn.LayerNorm(width)
        self.head = torch.nn.Linear(width, vocab, bias=False)

    def hidden(self, tokens, cache=None, allowed=None, positions=None):
        """The hidden states behind the last block. With ``cache``, the
        input's keys and values go to the slots from ``cache.position`` on,
        which moves behind them; ``allowed`` ([rows, 1, input positions,
        slots], bool) says which slots each input position reads."""
        count = tokens.shape[1]
        if positions is None:
            positions = torch.arange(count, device=tokens.device)[None, :]
        x = self.tokens(tokens) + self.places(positions)
        if cache is None:
            causal = torch.ones(count, count, dtype=torch.bool, device=x.device).tril()
            for block in self.blocks:
                x = block(x, allowed=causal)
            return x
        slots = cache.position + torch.arange(count, device=tokens.device)
        for i in range(len(self.blocks)):
            x = self.blocks[i](x, cache.keys[i], cache.values[i], slots, allowed)
        cache.position.add_(count)
        return x

    def forward(self, tokens, cache=None, allowed=None, positions=None):
        return self.head(self.norm(self.hidden(tokens, cache, allowed, positions)))


def stock_greedy(model, prompts, stop_ids, max_new_tokens, pad_id):
    """Greedy decoding with early exit as it is usually written: the new
    tokens of every sequence ([batch, max_new_tokens], ``pad_id`` behind a
    sequence's last token) and how many each got. A sequence that produces
    a stop token leaves the batch; the text so far goes through the model
    again at every step."""
    batch, device = prompts.shape[0], prompts.device
    tokens = torch.full(
        (batch, max_new_tokens), pad_id, dtype=torch.long, device=device
    )
    lengths = torch.zeros(batch, dtype=torch.long, device=device)
    alive = torch.arange(batch, device=device)
    text = prompts
    for t in range(max_new_tokens):
        token = model(text)[:, -1].argmax(-1)
        tokens[alive, t] = token
        lengths[alive] = t + 1
        keep = (~torch.isin(token, stop_ids)).nonzero().squeeze(-1)
        if keep.numel() == 0 or t + 1 == max_new_tokens:
            break
        alive = alive[keep]
        text = torch.cat([text[keep], token[keep, None]], 1)
    return tokens, lengths


class TinyDecoder:
    """What ``torch.vm.library.greedy.Greedy`` asks of a model family, for
    ``TinyLM``."""

    def refuses(self, model) -> str | None:
        if not isinstance(model, TinyLM):
            return f"the model is a {type(model).__name__}, not a TinyLM"
        return "the model is in training mode" if model.training else None

    def limit(self, model) -> int:
        return model.places.num_embeddings

    def dtype(self, model) -> torch.dtype:
        return model.tokens.weight.dtype

    def cache(self, model, rows: int, slots: int, device) -> TinyCache:
        return TinyCache(model, rows, slots)

    def tensors(self, cache: TinyCache) -> list[torch.Tensor]:
        return [*cache.keys, *cache.values]

    def seek(self, cache: TinyCache, position: torch.Tensor) -> None:
        cache.position.copy_(position)

    def blocks(self, model, tokens, cache, allowed, positions) -> None:
        model.hidden(tokens, cache, allowed, positions)

    def logits(self, model, tokens, cache, allowed, positions) -> torch.Tensor:
        return model(tokens, cache, allowed, positions)[:, -1]

    def chunk_logits(self, model, tokens, cache, allowed, positions, at):
        states = model.hidden(tokens, cache, allowed, positions)
        return model.head(model.norm(states.index_select(1, at.reshape(1))))[:, 0]

    def stock(self, model, prompts, stop_ids, max_new_tokens, pad_id):
        return stock_greedy(model, prompts, stop_ids, max_new_tokens, pad_id)
