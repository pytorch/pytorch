"""The hints of two examples' rows: torch.vm.regions puts `hint` (what to do) and `see` (where the skill says
more) on every row an entry of torch.vm.hints.HINTS matches, the same data the skill's table is generated from,
and torch.vm.explain prints them under the row.

Run on the CPU with one argument:
    diagnose   the function of the `diagnose` example
    stores     the model of the `effects` example, as written, under the default list
Prints each row of the model's own functions that has a hint: the row, then `hint:` and `see:`.
"""

import sys
import warnings

import torch

from . import _cellnet as cellnet
from ._look import EARLY, rows


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "diagnose"

    class Box:
        scale = 2.0
        seen = None

    box = Box()

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def step(x):
        y = body(x)
        print(end="")
        y = (y * 3).relu() + y.sigmoid()
        if (y > 0.5).any():
            y = y * box.scale
        s = y.sum().item()
        box.seen = y.shape[-1]
        return (y * s).exp()

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if which == "diagnose":
            g, only = vm(step, passes=EARLY), ("step", "body")
            for n in range(9):
                g(torch.randn(4, 8))
        else:
            model = cellnet.CellNet().eval()
            g, only = (
                vm(lambda x: model(x)),
                ("<lambda>", "CellNet.forward", "CellHead."),
            )
            for n in range(40):
                g(torch.randn(2, 3, 8, 8))
    said = set()
    for r in rows(g, only):
        if "hint" not in r or (r["state"], r["hint"]) in said:
            continue
        said.add((r["state"], r["hint"]))  # one row per kind
        why = (
            r["why"]
            if r["state"] != "region"
            else f"{r['variants']} variant(s), {r['runs']} runs, misses {r['misses']}"
        )
        print(
            f"{r['state']} {r['where']}: {why if len(why) < 160 else '... ' + why[-160:]}"
        )
        print(f"    hint: {r['hint']}")
        print(f"    see:  {r['see']}")
    print("vm.explain prints the hints too:", "      hint: " in vm.explain(g))
