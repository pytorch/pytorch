"""The counters a step advances, in one launch: ``increment_(tensors,
amount)`` is ``t.add_(amount)`` for each of ``tensors`` (distinct
one-element int64 tensors, as a key-value cache keeps one per layer); on
CUDA 32 of them per kernel launch, where a graph has a launch each.

    from torch.vm.library import counters
    passes = (*vm.DEFAULT_PASSES, counters.fuse_counters())

What ``fuse_counters`` matches: ``add_(n)`` with a whole number ``n`` on a
one-element int64 input of the graph, whose result nothing reads, which
stands behind every other reader of that input, and which is the only
write to it. Two or more of one amount become one call, where the last of
them stood. Everything else stays, and the row in ``torch.vm.explain``
says how many adds were taken.

The operator checks at every call that its tensors are distinct
one-element int64 tensors on one CUDA device, and adds one by one where
they are not: it never writes through a pointer it did not check.
"""

from typing import Any

import torch
import torch.fx
from torch.vm.kernels._shared import calls, val
from torch.vm.library import _shared
from torch.vm.library._shared import between, Pass, yes_or_no


_INCREMENT_SOURCE = (
    'extern "C" __global__ void increment('
    + ", ".join(f"long long* p{i}" for i in range(32))
    + r""", int n, int amount) {
    long long* p[32] = {"""
    + ", ".join(f"p{i}" for i in range(32))
    + r"""};
    const int i = threadIdx.x;
    if (i < n) p[i][0] += (long long)amount;
}
"""
)
_increment_kernels: dict[str, Any] = {}


@torch.library.custom_op("vmlibrary::increment_", mutates_args=("tensors",))
def increment_(tensors: list[torch.Tensor], amount: int) -> None:
    """``t.add_(amount)`` for each of ``tensors`` (distinct one-element
    int64 tensors): on CUDA, 32 of them per kernel launch."""
    fits = all(t.is_cuda and t.dtype == torch.int64 and t.numel() == 1 for t in tensors)
    fits = fits and len({t.data_ptr() for t in tensors}) == len(tensors)
    if (
        not fits
        or not -(2**31) <= amount < 2**31
        or len({t.device for t in tensors}) != 1
    ):
        for t in tensors:
            t.add_(amount)
        return
    kernel = _increment_kernels.get("k")
    if kernel is None:
        kernel = _increment_kernels["k"] = torch.cuda._compile_kernel(
            _INCREMENT_SOURCE, "increment"
        )
    for i in range(0, len(tensors), 32):
        some = list(tensors[i : i + 32])
        try:
            kernel(
                grid=(1, 1, 1),
                block=(32, 1, 1),
                args=[*some, *[some[0]] * (32 - len(some)), len(some), amount],
            )
        except RuntimeError:
            for t in some:
                t.add_(amount)
        else:
            _shared.count("increment_")
            torch.autograd.graph.increment_version(tuple(some))


class FuseCounters(Pass):
    """The block pass ``fuse_counters`` returns."""

    name = "fuse_counters"

    def __init__(self, at_least: int = 2, fallback: bool = False) -> None:
        self.at_least = between("at_least", at_least, 2, 32)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(at_least=at_least, fallback=fallback)

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        aten = torch.ops.aten
        graph = gm.graph
        if not any(calls(n, aten.add_.Tensor) for n in graph.nodes):
            return gm
        if gm.meta.get("vm_stage", "forward") != "forward":
            return gm
        at = {n: i for i, n in enumerate(graph.nodes)}
        groups: dict[int, list[torch.fx.Node]] = {}
        for node in graph.nodes:
            if (
                not calls(node, aten.add_.Tensor)
                or len(node.args) != 2
                or node.kwargs
                or node.users
            ):
                continue
            counter, amount = node.args
            cv = val(counter) if isinstance(counter, torch.fx.Node) else None
            if cv is None or counter.op != "placeholder" or type(amount) is not int:
                continue
            if (
                cv.dtype != torch.int64
                or cv.numel() != 1
                or not (cv.is_cuda or self.fallback)
            ):
                continue
            # Everything else that reads the counter comes before, and nothing else writes it.
            if any(u is not node and at[u] > at[node] for u in counter.users):
                continue
            if _shared.written_by(counter, [u for u in counter.users if u is not node]):
                continue
            groups.setdefault(amount, []).append(node)
        taken = 0
        for amount, adds in groups.items():
            counters = [n.args[0] for n in adds]
            if len(adds) < self.at_least or len(set(counters)) != len(counters):
                continue
            with graph.inserting_before(adds[-1]):
                graph.call_function(increment_._opoverload, (counters, amount))
            for n in adds:
                graph.erase_node(n)
            _shared.replaced(gm, increment_._opoverload)
            taken += len(adds)
        if taken:
            graph.lint()
            gm.recompile()
        self.say(gm, f"{taken} counter(s) advance in one launch of increment_ per 32")
        return gm


def fuse_counters(at_least: int = 2, fallback: bool = False) -> FuseCounters:
    """The block pass that advances a step's counters in one launch (see
    the module)."""
    return FuseCounters(at_least, fallback)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.counters.fuse_counters",
            "needs": "kernels for a regime: the counters of a static cache (one per layer) advanced in one launch",
            "knobs": {
                "at_least": "how many adds of one amount make a launch of their own, 2 to 32 (default 2)",
                "fallback": "take counters that are not on CUDA too; the operator then adds one by one (default False)",
            },
            "regime": "one-element int64 counters on CUDA, two or more advanced by one amount; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): 28 counters in one launch 995 us a step, each by a launch of its own 1,026 us",
            "guard": "takes only add_ of a whole number on a one-element int64 input, behind its last reader and its only write; the operator checks its tensors at every call and adds one by one where they are not distinct one-element int64 tensors on one CUDA device; measured by torch.vm.trial of this pass alone on a 28-layer model in bfloat16 (8 entries, against a float64 run): the operators' results bit for bit (whole numbers)",
            "example": "library_decode counters",
        }
    ]
)
