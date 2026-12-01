import itertools
import torch
from torch._export.passes.replace_view_ops_with_view_copy_ops_pass import ReplaceViewOpsWithViewCopyOpsPass

# Source - https://stackoverflow.com/a/4836734
# Posted by Mark Byers, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-01, License - CC BY-SA 4.0

import re

def natural_sort(l): 
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)



class ANSI:
    red="\033[0;31m"
    green= "\033[0;92m"
    reset= "\033[0m"
    glgreen = "\033[42m"
    glred = "\033[41m"


def _scbool(v:bool):
    pre = ANSI.glgreen if v else ANSI.glred
    post = ANSI.glgreen if v else ""
    return f"{pre}.{ANSI.reset}"

class M(torch.nn.Module):
    def forward(self, x, a, b): return x[a.item() : b.item()]
_r = [-20, -12, -4]
inputs = (torch.randn(12, 6), torch.tensor(1), torch.tensor(5))
ep = torch.export.export(M(), inputs,  strict=False)
ep = ep._transform_do_not_use(ReplaceViewOpsWithViewCopyOpsPass())
(_expr, ) = [n.meta["val"].shape[0].node.expr for n in ep.graph.nodes if n.target == torch.ops.aten.slice_copy.Tensor]
_a, _b = [n.meta["val"].node.expr for n in ep.graph.nodes if n.target == torch.ops.aten.item.default]


for s, e in itertools.product(range(-13, 15, 3), range(-13, 15, 3)):
    _r1 = M()(inputs[0], torch.tensor(s), torch.tensor(e)).shape[0]
    _r2 = int(_expr.subs({_a:s, _b:e}))
    print(_scbool(_r1 == _r2), end="")
print("\n")
# _a, _b = [n.meta["val"].node.expr for n in ep.graph.nodes
#           if n.target == torch.ops.aten.item.default]
# print(_a, _b)
# for n in ep.graph.nodes: print(n.meta["val"], n.target)
# print(_u)
