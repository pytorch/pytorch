"""The rewrite loop on a model: diagnose, rewrite the one instruction the report names, check, look again.

cellnet.CellNet is the model's source (not edited). Each of its heads stores three attributes on itself at
every call and decodes with subscript stores; torch.vm.regions says so, and its backbone is in no region.
The forward below is the same program in another form:
    - the head computes into locals and RETURNS what it would have stored; the stores are made after the
      tensor work, on the same module, with the same values (every store the original makes is still made);
    - `t[index] = v` becomes capture.assign_ (the slice and an in-place copy), `t[index] *= v` capture.imul_;
    - what is handed out of the tensor work is a tuple (a list built by append would be one region
      too: constructs list_handed_out);
    - every caller on the way to the head calls the rewritten function behind a guard, and the model's own
      `module(...)` otherwise. The model object is not changed.

Run on the CPU with one argument:
    original    the model's own forward on torch.vm: the report
    rewritten   the forward below on torch.vm: the report (one region), and every call checked
    probes      the forward below, uncompiled and compiled, against the model's own forward on the same
                model object in each state a harness would put it in; the stores compared too
"""

import sys

import torch

from . import _cellnet as cellnet
from ._capture import assign_, cell_grid, imul_, runs_forward_only, S
from ._look import report, same


__all__: list[str] = []

vm = torch.vm
_NET_FORWARD = cellnet.CellNet.forward
_HEAD_FORWARD = cellnet.CellHead.forward
_HEAD_LOCATE = cellnet.CellHead.locate
_XY, _REACH = S[..., :2], S[..., 2]


def _head(m, feat):
    """cellnet.CellHead.forward(m, feat) with locate inlined and nothing stored on m. Returns (what forward
    returns, what locate would have stored)."""
    rows, cols = feat.shape[-2:]
    cell_xy = cell_grid(rows, cols, feat.device)
    raw = m.predict(feat).permute(0, 2, 3, 1)
    raw = raw.reshape(len(feat), rows, cols, -1, m.FIELDS)
    if m.training:
        return raw, (rows, cols, cell_xy)
    out = raw.sigmoid()
    assign_(out, _XY, (out[_XY] + cell_xy) * m.pixels)
    imul_(out, _REACH, m.reaches)
    return (out.flatten(1, 3), raw), (rows, cols, cell_xy)


def _net(model, image):
    """cellnet.CellNet.forward(model, image); returns (its result, the stores of the heads it ran itself)."""
    feat, found, kept = model.stem(image), [], ()
    for level, m in zip(model.levels, model.heads):
        feat = level(feat)
        if (
            runs_forward_only(m, cellnet.CellHead, _HEAD_FORWARD)
            and type(m).locate is _HEAD_LOCATE
            and "locate" not in m.__dict__
        ):
            result, stored = _head(m, feat)
            kept = kept + ((m, stored),)  # a tuple: it leaves the region
        else:
            result = m(feat)
        found.append(result)
    if model.training:
        return found, kept
    decoded = torch.cat([out for out, _ in found], dim=1)
    return (decoded, [raw for _, raw in found]), kept


def _make(model):
    def call(x):
        if runs_forward_only(model, cellnet.CellNet, _NET_FORWARD):
            result, kept = _net(model, x)
            # The stores the model's heads make at every call, after the tensor work, in the model's order.
            for m, (rows, cols, cell_xy) in kept:
                m.rows, m.cols = rows, cols
                m.cell_xy = cell_xy
            return result
        return model(x)

    return call


def _stored(model):
    return [(m.rows, m.cols, m.cell_xy) for m in model.heads]


def _check(fn, model, x):
    """fn(x) against model(x) on the same model object: the results, and what the heads hold afterwards."""
    got, mine = fn(x), _stored(model)
    want, theirs = model(x), _stored(model)
    return same(got, want) and same(mine, theirs)


def _probes(fn, model):
    """Each state a harness puts the model in, checked, then undone. Returns the names of those that failed."""
    failed = []

    def probe(name, x=None):
        x = torch.randn(2, 3, 8, 8) if x is None else x
        if not _check(fn, model, x):
            failed.append(name)

    probe("the timed shape")
    probe("another batch size", torch.randn(5, 3, 8, 8))
    probe("another image size", torch.randn(2, 3, 16, 8))
    conv = model.stem.conv.weight
    conv.mul_(1.5)
    probe("a weight updated in place")
    conv.div_(1.5)
    h = model.heads[0]
    h.pixels = 3.0
    probe("an attribute the forward reads (a head's pixels per cell)")
    h.pixels = 2.0
    old = h.reaches
    h.reaches = old * 2
    probe("a buffer rebound to a new tensor")
    h.reaches = old
    model.train()
    probe("train mode (another structure of the result)")
    model.eval()
    handle = h.register_forward_hook(lambda m, args, result: None)
    probe("a forward hook on a head (the guard fails: the head's own __call__ runs)")
    handle.remove()
    locate = cellnet.CellHead.locate
    cellnet.CellHead.locate = lambda self, feat: locate(self, feat)
    probe("locate patched on the class (the guard fails)")
    cellnet.CellHead.locate = locate
    probe("the timed shape again")
    return failed


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "rewritten"
    torch.manual_seed(0)
    model = cellnet.CellNet().eval()
    forward = (lambda x: model(x)) if which == "original" else _make(model)
    with torch.no_grad():
        if which == "probes":
            print("uncompiled forward, probes that failed:", _probes(forward, model))
        g = vm(forward)  # the default list on its stock schedule: regions from call 24
        wrong = sum(not _check(g, model, torch.randn(2, 3, 8, 8)) for _ in range(40))
        print(
            f"{which}: {wrong} of 40 calls differ from the model's own forward (results and stores)"
        )
        if which == "probes":
            print("compiled forward, probes that failed:", _probes(g, model))
    names = (
        ("<lambda>", "CellNet.forward", "CellHead.")
        if which == "original"
        else ("call", "_net", "_head")
    )
    report(g, only=names)
