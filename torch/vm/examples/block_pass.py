"""A block pass: a function (gm, input_types) -> gm that edits a region's FX graph of aten operations.

The pass here is exact (max of maxes), so the default list's promise holds with it: a 2-d max pool over a
kh x kw window whose indices nobody uses becomes a kh x 1 pool followed by a 1 x kw pool.

Run on the CPU. Prints the pool nodes of the graph before and after, that nine calls equal eager bit for
bit, and what torch.vm.explain says the pass list made of the region.
"""

import operator

import torch
import torch.nn.functional as F

from ._look import EARLY, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    POOL = torch.ops.aten.max_pool2d_with_indices.default

    def separable_max_pool(
        gm: torch.fx.GraphModule, input_types
    ) -> torch.fx.GraphModule:
        g = gm.graph
        print(
            "the pass sees inputs",
            input_types,
            "and",
            sum(n.target is POOL for n in g.nodes),
            "pool node(s)",
        )
        for n in list(g.nodes):
            if (
                n.op != "call_function"
                or n.target is not POOL
                or n.kwargs
                or len(n.args) != 4
            ):
                continue
            # Only the values are used (item 0 of the pair), never the indices.
            if not all(
                u.target is operator.getitem and u.args[1] == 0 for u in n.users
            ):
                continue
            x, (kh, kw), (sh, sw), (ph, pw) = n.args
            if kh * kw < 16:
                continue
            with g.inserting_before(n):
                rows = g.call_function(POOL, (x, [kh, 1], [sh, 1], [ph, 0]))
                rows0 = g.call_function(operator.getitem, (rows, 0))
                cols = g.call_function(POOL, (rows0, [1, kw], [1, sw], [0, pw]))
            n.replace_all_uses_with(cols)
            g.erase_node(n)
        gm.recompile()
        print("the pass leaves", sum(n.target is POOL for n in g.nodes), "pool node(s)")
        return gm

    def spp(x):
        y = (x.sin() + 1).tanh()
        return torch.cat(
            [y, F.max_pool2d(y, 5, 1, 2), F.max_pool2d(y, 9, 1, 4)], 1
        ).relu()

    g = vm(spp, passes=(*EARLY, separable_max_pool))
    for call in range(9):
        x = torch.randn(2, 3, 16, 16)
        if not same(g(x), spp(x)):
            raise AssertionError(f"call {call} differs from eager")
    print("nine calls bit for bit equal to eager")
    print(vm.explain(g, block=1))
