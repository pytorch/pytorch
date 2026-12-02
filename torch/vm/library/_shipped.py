"""The catalogue's entries for what torch.vm has outside this package: the
engine's passes that move a cut, its lowerings, its kernel passes, and what
a kernel of your own goes in and is proved through. Data only: a name here
is imported when its entry is asked for in full (``torch.vm.library.resolve``).

``regime`` says where a piece pays. A figure in it is printed by the
entry's example on the CPU; what was measured on a GPU is in the piece's
own documentation and is cited as that, without the figure.
"""

from typing import Any


CATALOG: list[dict[str, Any]] = [
    {
        "name": "torch.vm.passes.Effects",
        "needs": "the model's own code as the engine can capture it: a layer stores per-call values on itself",
        "knobs": {},
        "regime": "in FRONT of the list: 2 region runs per call become 1",
        "guard": "your promise that every region may make its code's stores again after its graph: compare the stores with eager's too. Behind a block pass the list raises. The example's 2 runs of 7 operators become 1 run of 52",
        "example": "effects effects",
    },
    {
        "name": "torch.vm.passes.PureCalls",
        "needs": "the model's own code as the engine can capture it: C code between tensor work that only computes",
        "knobs": {
            "rounds": (
                "how many call levels pure code is widened through before regions are observed",
                5,
            ),
            "pure": (
                "callables every call of which is taken as one that only computes",
                (),
            ),
        },
        "regime": "a refused block becomes one region (CPU example)",
        "guard": 'vm.configure(LIST, pure_calls={"pure": (f,)}) is your promise that f writes nothing that outlives it and depends only on its arguments and the state it reads; what it reads is checked at the entry',
        "example": "pure_calls pure",
    },
    {
        "name": "torch.vm.passes.Inductor",
        "needs": "a lowering: Inductor's code for a region, one CUDA graph",
        "knobs": {
            "config": (
                'patches of torch._inductor.config while it compiles; the fast list has {"triton.cudagraphs": True}',
                None,
            ),
            "min_operators": (
                "a forward graph of fewer operators is left as it is: no build for each of its variants, no copies of its results",
                0,
            ),
        },
        "regime": "the last block pass, no gradients, tensors of one CUDA device",
        "guard": "every result is handed out as a copy; what a compiled block does not keep of eager's (drawn numbers, a view relation, the version counter of a written input) and a GPU measurement are in its documentation",
        "example": "fast_vs_default fast",
    },
    {
        "name": "torch.vm.passes.InductorSegments",
        "needs": "a lowering: a graph that repeats a block, each distinct piece compiled once",
        "knobs": {
            "config": ("patches of torch._inductor.config, as for Inductor", None),
            "at_least": (
                "how many repeats of a block a graph has to have to be cut; one without is lowered whole, with a row",
                2,
            ),
            "whole": (
                "compile the whole graph too and add its count of kernel calls to the row: for a measurement, it costs the whole build",
                False,
            ),
        },
        "regime": "the layers of a model or the steps of a loop in one region: a build pays for one layer",
        "guard": "where to cut is found on the graph alone; the pieces run in the graph's order and are remembered per process. The example's 94 nodes are 8 pieces of 3 kinds, equal to Inductor's whole graph bit for bit on 12 of 12 calls",
        "example": "segments",
    },
    {
        "name": "torch.vm.passes.static_parameters",
        "needs": "a lowering: weights a CUDA graph reads in place",
        "knobs": {},
        "regime": "in front of Inductor with CUDA graphs (vm.FAST has it)",
        "guard": "sound because a region is handed the same weight tensors on every call; a weight bound to another tensor is traced again",
        "example": "fast_vs_default fast",
    },
    {
        "name": "torch.vm.passes.split_addmm",
        "needs": "a lowering: addmm as the product and the bias apart, for the compiler behind it to fuse",
        "knobs": {},
        "regime": "a decode step of a few rows on a GPU: one launch less per linear layer",
        "guard": "the sum is rounded after the product instead of with it (the last bit may differ); an addmm with other factors, one written in place and one that is not of one real floating point dtype stay",
        "example": "library_greedy mask",
    },
    {
        "name": "torch.vm.lower_to",
        "needs": "a lowering: a callable of your own, bound to the weights",
        "knobs": {
            "fn": ("the callable of all the graph's inputs", None),
            "bind": (
                "bind(constants) returns the callable of the other inputs; asked again when a weight's memory is elsewhere",
                None,
            ),
        },
        "regime": "from a block pass, bound again only when a weight moves",
        "guard": "what the callable returns is taken for the values and copied out; a weight written in place causes no new bind (the example binds 2 weights once, and again after `w.data = ...`), one of another shape or dtype a new trace",
        "example": "lower_bind",
    },
    {
        "name": "torch.vm.cudnn_fused.fuse_convolutions",
        "needs": "kernels for a regime: conv2d + batch norm + (Leaky)ReLU + shortcut",
        "knobs": {},
        "regime": "CUDA with cuDNN 9, float32 or bfloat16: 1 kernel per layer",
        "guard": "each kernel is checked on the traced run (vm.swap_checked) and nothing derived from a weight is kept; off CUDA, in training mode, with groups or dilation the nodes stay, with a row in vm.explain. Not run on a GPU for this page: its documentation has what it guarantees",
        "example": "library_catalog convolution_inference",
    },
    {
        "name": "torch.vm.cudnn_fused.cascade_pools",
        "needs": "kernels for a regime: stride-1 max pools of one tensor, odd windows",
        "knobs": {},
        "regime": "any device, the same bits: 3 pools become 6 of one dimension",
        "guard": "exact: only pools of stride 1 with odd windows are written again, the others stay",
        "example": "library_catalog convolution_inference",
    },
    {
        "name": "torch.vm.kernels.fuse_attention",
        "needs": "kernels for a regime: attention over a cache with repeated heads",
        "knobs": {},
        "regime": "bfloat16 on CUDA, head size 64, 128 or 256, no gradients",
        "guard": "checked on the traced run; another dtype or mask form, dropout, a causal flag, a cache the block writes part by part: the nodes stay, with a row in vm.explain. The cache is read where it is. Not run on a GPU for this page",
        "example": "library_catalog kernels",
    },
    {
        "name": "torch.vm.kernels.fuse_linears",
        "needs": "kernels for a regime: products of 1 to 8 rows, one input's weights",
        "knobs": {},
        "regime": "bfloat16 on CUDA, inner size a multiple of 128 up to 4096",
        "guard": "checked on the traced run; more rows, another dtype, a larger weight, gradients: the nodes stay, with a row in vm.explain. Weights are read where they are on every call. Not run on a GPU for this page",
        "example": "library_catalog kernels",
    },
    {
        "name": "torch.vm.swap_checked",
        "needs": "a kernel nobody wrote yet: your kernel in the place of nodes you name",
        "knobs": {
            "rtol": (
                "how far a kernel without an rtol of its own may be from its nodes; None: vm.tolerance of the dtype",
                None,
            ),
        },
        "regime": "a region that does not write what it reads (on its trace)",
        "guard": "vm.Kernel(nodes, target, args) per kernel, compared once on the traced run's values; no operator that writes or draws runs again (the example's counter stays eager's), so a kernel that reads memory in front of the graph's last write to it cannot be checked: it is left out, as one that differs or raises is, with a row in vm.explain. A step that reads its state and then writes it has only such kernels",
        "example": "checked_swap checked",
    },
    {
        "name": "torch.vm.swap",
        "needs": "a kernel nobody wrote yet: operators named in order, as one call",
        "knobs": {
            "check": (
                "compare with the replaced operators on the region's first 8 calls (True), on that many, or never (False)",
                True,
            ),
            "rtol": ("relative tolerance of the comparison", 1e-4),
            "atol": ("absolute tolerance of the comparison", 1e-6),
        },
        "regime": "checked on the region's first 8 calls",
        "guard": "vm.Mismatch out of a call where the kernel differs from the operators it replaced; a run that writes or draws is left as it is",
        "example": "swap right",
    },
    {
        "name": "torch.vm.trial",
        "needs": "a kernel nobody wrote yet: a candidate on ONE region of a running program",
        "knobs": {
            "passes": (
                "the block passes the region is lowered with in the place of its own",
                (),
            ),
            "kernels": (
                "a function of the region's graph that returns vm.Kernels",
                None,
            ),
            "entries": ("how many of the region's next runs are kept (1 to 64)", 8),
            "rounds": ("timed rounds of both forms", 5),
            "rtol": ("relative tolerance in the place of the dtype's", None),
            "atol": ("absolute tolerance", None),
            "judge": (
                "f(reference, candidate, entry) for your task's own rule; vm.no_worse()",
                None,
            ),
            "copy": (
                "keep a copy of every input (a program that writes its inputs between calls)",
                False,
            ),
            "fresh": (
                "lower again a candidate the region was tried with before",
                False,
            ),
        },
        "regime": "proved on the region's next 8 runs, both forms timed in turn",
        "guard": "compared with the region's recorded operators; WRONG names the entry and the element and keep() refuses; results that carry gradients and a region that draws are refused; no other region is built again",
        "example": "trial right",
    },
    {
        "name": "torch.vm.no_worse",
        "needs": "a kernel nobody wrote yet: reduced precision, judged against float64",
        "knobs": {
            "factor": (
                "how many times the present form's error the candidate's may be",
                2.0,
            ),
        },
        "regime": "vm.trial(..., judge=vm.no_worse(4.0)) (CPU example)",
        "guard": "holds the largest and the root mean square error per tensor to `factor` times the present form's; without a float64 run it says so and holds the dtype's tolerance",
        "example": "trial judge",
    },
    {
        "name": "torch.vm.kernel_times",
        "needs": "the device's constants: each kernel's time IN THE STEP of your program",
        "knobs": {
            "calls": (
                "how many of the next runs of each region are timed; 0 takes a request back; None reads",
                None,
            ),
        },
        "regime": "timed runs of the program's calls (TORCH_VM_PROF_KERNELS=3)",
        "guard": "a region's first runs under the profiler are not kept; take a step's time from a start without kernel timing",
        "example": "profile kernels",
    },
]
