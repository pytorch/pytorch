import torch
from torch._export.passes.replace_view_ops_with_view_copy_ops_pass import ReplaceViewOpsWithViewCopyOpsPass

class M(torch.nn.Module):
    def forward(self, x, a, b): return x[a.item() : b.item()]

inputs = (torch.randn(12, 6), torch.tensor(1), torch.tensor(5))
ep = torch.export.export(M(), inputs, dynamic_shapes={"x":{0:torch.export.Dim.DYNAMIC}, "a":None, "b":None}, strict=False)
ep = ep._transform_do_not_use(ReplaceViewOpsWithViewCopyOpsPass())
print([n.meta for n in ep.graph.nodes])
