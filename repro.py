import torch
from torch._export.passes.replace_view_ops_with_view_copy_ops_pass import ReplaceViewOpsWithViewCopyOpsPass

class ANSI:
    red="\033[0;31m"
    green= "\033[0;92m"
    reset= "\033[0m"
    glgreen = "\033[42m" 


def _scbool(v:bool): 
    pre = ANSI.green if v else ANSI.red
    post = ANSI.glgreen if v else ""
    return f"{pre}{v}{ANSI.reset}{post}"

class M(torch.nn.Module):
    def forward(self, x, a, b): return x[a.item() : b.item()]

inputs = (torch.randn(12, 6), torch.tensor(1), torch.tensor(5))
ep = torch.export.export(M(), inputs, dynamic_shapes={"x":{0:torch.export.Dim.DYNAMIC}, "a":None, "b":None}, strict=False)
ep = ep._transform_do_not_use(ReplaceViewOpsWithViewCopyOpsPass())
for n in ep.graph.nodes: print(_scbool(n.target == torch.ops.aten.slice_copy.Tensor), n.target, n.meta["val"], ANSI.reset)
