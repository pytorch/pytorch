"""The stores pass: vm.passes.Effects() in front of a list, on a model whose layers store on themselves at
every call and read the stores back (_cellnet.CellNet, as it is written).

Without the pass a store on an object that existed before the call is a cut: the model's backbone is in no
region, and the region that reads the stored grid back never runs. With it every region carries the writes of
its code: its trace records each (the object, the operation, the value) and every run makes them again, in
order, after its graph ran.

Run on the CPU with one argument:
    default     vm.DEFAULT_PASSES: the report, region runs per call, operators in the regions that ran
    effects     (vm.passes.Effects(), *vm.DEFAULT_PASSES): one region; results AND stores compared with eager
    order       (*vm.FAST, vm.passes.Effects()): a cfg pass behind a block pass raises
    take_write  a cfg pass that takes chosen writes (cfg.writes(), cfg.take_write): those of the layer's
                locate and of nn.Module.__setattr__, through which a store on a module goes
"""

import sys
import warnings

import torch

from . import _cellnet as cellnet
from ._look import region_runs, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "effects"
    torch.manual_seed(0)
    model, ref = cellnet.CellNet().eval(), cellnet.CellNet().eval()
    ref.load_state_dict(model.state_dict())

    def call(x):
        return model(x)

    def stored(m):  # what the heads hold after a call
        return [(h.rows, h.cols, h.cell_xy) for h in m.heads]

    def take(cfg: vm.Cfg) -> None:
        if "locate" in cfg.qualname or "__setattr__" in cfg.qualname:
            for write in cfg.writes():
                cfg.take_write(write)

    if which == "order":
        try:
            vm(call, passes=(*vm.FAST, vm.passes.Effects()))
        except ValueError as e:
            print("ValueError:", e)
        sys.exit(0)
    passes = {
        "default": vm.DEFAULT_PASSES,
        "effects": (vm.passes.Effects(), *vm.DEFAULT_PASSES),
        "take_write": (*vm.DEFAULT_PASSES, take),
    }[which]
    g = vm(call, passes=passes)  # the stock schedule: regions from call 24
    wrong = 0
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(60):
            if n == 50:
                before = region_runs(g)
            x = torch.randn(2, 3, 8, 8)
            got, mine = g(x), stored(model)
            want, theirs = ref(x), stored(ref)
            wrong += not (same(got, want) and same(mine, theirs))
    regions = [r for r in vm.regions(g) if r["state"] == "region"]
    print(
        f"{which}: {wrong} of 60 calls differ from eager (results and what the heads hold); region runs per call {(region_runs(g) - before) / 10}; operators in the regions that ran: {sum(r['ops'] for r in regions if r['runs'])}"
    )
    for r in regions:
        if r["effects"]:
            print(f"  effects of {r['where']}: {r['effects']}")
    report(g, only=("call", "CellNet.forward", "CellHead."))
    print(
        "the cfg pass took writes of:",
        sorted({n.split(": take: ")[0] for n in g.__vm_program__.cfg_notes}),
    )
