"""The model of the examples that are about stores (effects, rewrite_stores, timeline, hinted, profile): a
small convolutional network written for them, with the two habits the engine's report names.

    ConvUnit   a convolution, a batch norm and an activation
    CellHead   reads a feature map as a few candidates per cell of the map. It needs to know where each cell
               is, works that out from the map's size at EVERY call, keeps it on itself (rows, cols,
               cell_xy) and reads it back: stores on an object that was there before the call. In eval mode
               it decodes with stores into slices of a tensor it made.
    CellNet    a stem, then levels in a ModuleList called in a loop with a head behind each level; what the
               heads give is collected with append.

The weights are random: the examples compare with eager, they predict nothing.
"""

import torch
from torch import nn


__all__: list[str] = []


class ConvUnit(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(cout)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class CellHead(nn.Module):
    """Per cell of a feature map, one candidate per entry of `reaches`: (x, y, reach, score)."""

    FIELDS = 4

    def __init__(self, channels, reaches, pixels):
        super().__init__()
        self.predict = nn.Conv2d(channels, len(reaches) * self.FIELDS, 1)
        self.register_buffer("reaches", torch.tensor(reaches))
        self.pixels = pixels  # image pixels per cell of the map this head reads
        self.rows = self.cols = 0
        self.cell_xy = None

    def locate(self, feat):
        """Keeps on the layer where each cell of this map is; forward reads it back."""
        rows, cols = feat.shape[-2:]
        self.rows, self.cols = rows, cols
        across = torch.arange(cols, device=feat.device, dtype=torch.float32)
        down = torch.arange(rows, device=feat.device, dtype=torch.float32)
        across, down = across.expand(rows, cols), down.unsqueeze(1).expand(rows, cols)
        # [rows, cols, 1, 2]: (x, y) of a cell, for each of its candidates
        self.cell_xy = torch.stack((across, down), dim=-1).unsqueeze(2)

    def forward(self, feat):
        self.locate(feat)
        raw = self.predict(feat).permute(0, 2, 3, 1)
        raw = raw.reshape(len(feat), self.rows, self.cols, -1, self.FIELDS)
        if self.training:
            return raw
        out = raw.sigmoid()
        out[..., :2] = (out[..., :2] + self.cell_xy) * self.pixels  # x, y in pixels
        out[..., 2] *= self.reaches  # the reach of each candidate
        return out.flatten(1, 3), raw


class CellNet(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.stem = ConvUnit(3, width)
        self.levels = nn.ModuleList(
            [ConvUnit(width, width, stride=2), ConvUnit(width, 2 * width, stride=2)]
        )
        self.heads = nn.ModuleList(
            [
                CellHead(width, (1.0, 2.5), 2.0),
                CellHead(2 * width, (4.0, 7.0, 11.0), 4.0),
            ]
        )

    def forward(self, image):
        feat, found = self.stem(image), []
        for level, head in zip(self.levels, self.heads):
            feat = level(feat)
            found.append(head(feat))
        if self.training:
            return found
        decoded = torch.cat([out for out, _ in found], dim=1)
        return decoded, [raw for _, raw in found]
