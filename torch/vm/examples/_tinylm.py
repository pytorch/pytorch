"""A small decoder-only language model with a static key-value cache, written for the examples and tests of
torch.vm.library: one decode step (one new token per sequence) has the shape of a large model's.

    TinyDecoder(hidden=64, heads=4, kv_heads=2, layers=2, slots=32, batch=2, vocabulary=96)

Each layer keeps its cache as buffers: ``keys`` and ``values`` [batch, kv_heads, slots, hidden // heads], written
in place at ``position``, a one-element int64 counter the layer advances in place. A layer: RMS normalization
(computed in float32), query / key / value projections, the query and key normalized and rotated (a rotary
embedding), the new row written into the cache, attention of the one new position over the cache with a boolean
mask (each key-value head serves heads // kv_heads query heads), an output projection and a residual; then RMS
normalization, silu(gate) * up, a down projection and a residual. ``forward(ids)`` returns the next token's
logits [batch, vocabulary]. ``put_back(position)`` sets every layer's counter (a harness does, between calls).
``mask="float"`` hands the attention an additive mask; ``peek=True`` gives each cache a second reader;
``dropout`` is the attention's in training mode.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


__all__: list[str] = []


class Norm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(1.0 + 0.1 * torch.randn(size))
        self.eps = eps

    def forward(self, x):
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * wide.to(x.dtype)


def turned(t, cos, sin):
    half = t.shape[-1] // 2
    return t * cos + torch.cat((-t[..., half:], t[..., :half]), dim=-1) * sin


class Layer(nn.Module):
    def __init__(self, hidden, heads, kv_heads, slots, batch, middle, dropout, peek):
        super().__init__()
        self.heads, self.kv_heads, self.dim, self.dropout = (
            heads,
            kv_heads,
            hidden // heads,
            dropout,
        )
        self.peek = peek
        self.norm1, self.norm2 = Norm(hidden), Norm(hidden)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, kv_heads * self.dim, bias=False)
        self.v = nn.Linear(hidden, kv_heads * self.dim, bias=False)
        self.q_norm, self.k_norm = Norm(self.dim), Norm(self.dim)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Linear(hidden, middle, bias=False)
        self.up = nn.Linear(hidden, middle, bias=False)
        self.down = nn.Linear(middle, hidden, bias=False)
        self.register_buffer("keys", torch.zeros(batch, kv_heads, slots, self.dim))
        self.register_buffer("values", torch.zeros(batch, kv_heads, slots, self.dim))
        self.register_buffer("position", torch.zeros(1, dtype=torch.long))

    def repeated(self, t):
        b, h, s, d = t.shape
        rep = self.heads // self.kv_heads
        return t[:, :, None, :, :].expand(b, h, rep, s, d).reshape(b, h * rep, s, d)

    def forward(self, x, cos, sin, mask):
        b = x.shape[0]
        h = self.norm1(x)
        q = self.q_norm(self.q(h).view(b, 1, self.heads, self.dim)).transpose(1, 2)
        k = self.k_norm(self.k(h).view(b, 1, self.kv_heads, self.dim)).transpose(1, 2)
        v = self.v(h).view(b, 1, self.kv_heads, self.dim).transpose(1, 2)
        q, k = turned(q, cos, sin), turned(k, cos, sin)
        index = torch.arange(1, device=x.device) + self.position
        self.keys.index_copy_(2, index, k)
        self.values.index_copy_(2, index, v)
        self.position.add_(1)
        p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(
            q,
            self.repeated(self.keys),
            self.repeated(self.values),
            attn_mask=mask,
            dropout_p=p,
        )
        x = x + self.o(a.transpose(1, 2).reshape(b, 1, -1))
        if self.peek:
            # A second reader of the cache.
            x = x + self.keys.mean() * 0
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class TinyDecoder(nn.Module):
    def __init__(
        self,
        hidden=64,
        heads=4,
        kv_heads=2,
        layers=2,
        slots=32,
        batch=2,
        vocabulary=96,
        middle=96,
        dropout=0.0,
        mask="bool",
        peek=False,
    ):
        super().__init__()
        self.slots, self.dim, self.mask = slots, hidden // heads, mask
        self.embed = nn.Embedding(vocabulary, hidden)
        self.layers = nn.ModuleList(
            Layer(hidden, heads, kv_heads, slots, batch, middle, dropout, peek)
            for _ in range(layers)
        )
        self.norm = Norm(hidden)
        self.head = nn.Linear(hidden, vocabulary, bias=False)
        self.register_buffer(
            "frequencies",
            1.0 / (10000.0 ** (torch.arange(0, self.dim, 2).float() / self.dim)),
        )
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=1.0 / math.sqrt(p.shape[1]))

    def put_back(self, position):
        for layer in self.layers:
            layer.position.fill_(position)

    def forward(self, ids):
        x = self.embed(ids)
        start = self.layers[0].position
        positions = (torch.arange(x.shape[1], device=x.device) + start)[None]
        angles = positions.float()[:, :, None] * self.frequencies[None, None, :]
        twice = torch.cat((angles, angles), dim=-1)
        cos, sin = twice.cos().to(x.dtype)[:, None], twice.sin().to(x.dtype)[:, None]
        mask = (torch.arange(self.slots, device=x.device) <= start).view(
            1, 1, 1, self.slots
        )
        if self.mask == "float":
            mask = torch.zeros(
                1, 1, 1, self.slots, dtype=x.dtype, device=x.device
            ).masked_fill(~mask, float("-inf"))
        for i in range(len(self.layers)):
            x = self.layers[i](x, cos, sin, mask)
        return self.head(self.norm(x))[:, -1]
