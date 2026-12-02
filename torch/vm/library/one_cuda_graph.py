"""A lowering for ``torch.vm``: Inductor compiles a region's graph, and ONE
CUDA graph bound to the region's constants runs it.

``one_cuda_graph(config)`` is a block pass, the last of a list. It compiles
the graph with Inductor (without Inductor's own CUDA graphs) and returns it
lowered with ``vm.lower_to(gm, bind=...)``: the VM hands the region's
constants (its weights and the other tensors it reads from state, a cache
it writes among them) over once, and again when one of them is somewhere
else, so the callable of the remaining inputs is: copy them to fixed
tensors, replay one CUDA graph that reads and writes the constants where
they are, hand back the graph's results (a region copies what it hands
on). Inputs that come back at the same addresses (a caller that hands a
few tensors in turn) get a recording of their own that reads them where
they are, without the copy: after ``sightings`` calls at one place, for up
to ``places`` places. The first call after a bind runs the compiled code
as it is (which also loads its kernels), the second records the graph.

    from torch.vm.library import one_cuda_graph
    passes = (*vm.DEFAULT_PASSES, vm.passes.static_parameters, one_cuda_graph.one_cuda_graph())

``vm.passes.static_parameters`` in front makes the parameters static
inputs of what Inductor compiles.

What it assumes, and checks on the graph it is handed: a forward graph
whose inputs are dense real CUDA tensors on one device, every value on
that device with a fixed shape, no gradients, every write to an input a
write to a constant of the region, no result that is (a view of) an input,
and at least one constant. A region that is not of that kind goes to the
stock pass (``vm.passes.Inductor`` with CUDA graphs) with a row in
``torch.vm.explain`` that says which of these it is not. At run time a call
whose inputs are not shaped as the recorded ones, and every call after a
recording failed, runs the compiled code without the graph.
"""

from typing import Any

import torch
import torch.fx
from torch.vm._examples import raw
from torch.vm._graph import below_autocast, lower_to, note
from torch.vm.library import _shared
from torch.vm.library._shared import between


def _origin(node):
    """The node whose memory ``node`` may be in: itself, or what it is (or may be) a view of."""
    seen = set()
    while node not in seen:
        seen.add(node)
        if node.op != "call_function":
            return node
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            return None
        name = schema.name
        aliases = any(r.alias_info is not None for r in schema.returns) or name in (
            "aten::_unsafe_view",
            "aten::alias",
        )
        if not aliases:
            return node
        first = node.args[0] if node.args else None
        if not isinstance(first, torch.fx.Node):
            return None
        node = first
    return None


def _takes(gm, inputs, const_names):
    """Whether one recorded CUDA graph over fixed copies of the inputs that are no constants does what the
    compiled graph does (see the top of this file), else why not."""
    if gm.meta.get("vm_stage", "forward") != "forward":
        return "not a forward graph"
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    device = None
    for x in inputs:
        if not isinstance(x, torch.Tensor) or not x.is_cuda:
            return "an input is no CUDA tensor"
        if device is None:
            device = x.device
        if x.device != device or x.is_sparse or x.is_quantized or x.is_complex():
            return "inputs on several devices, or not dense real tensors"
    if device is None:
        return "no inputs"
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return "may need gradients"
    free = {p for p in placeholders if p.name not in const_names}
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        vals = val if isinstance(val, (tuple, list)) else (val,)
        for v in vals:
            if isinstance(v, torch.Tensor):
                if v.device != device:
                    return "a value on another device"
                if not all(type(s) is int for s in v.shape):
                    return "a shape that is not fixed"
            elif v is not None and not isinstance(v, (int, float, bool)):
                return "a value that is no tensor"
        if node.op == "call_function":
            schema = getattr(node.target, "_schema", None)
            if schema is None:
                if node.target.__module__ != "_operator":
                    return f"a call of {node.target} (no operator)"
                continue
            if schema.is_mutable:
                # Every argument the schema says is written (a list of tensors: each of them).
                for i, a in enumerate(schema.arguments):
                    if a.alias_info is None or not a.alias_info.is_write:
                        continue
                    given = (
                        node.args[i] if i < len(node.args) else node.kwargs.get(a.name)
                    )
                    for one in given if isinstance(given, (tuple, list)) else (given,):
                        origin = (
                            _origin(one) if isinstance(one, torch.fx.Node) else None
                        )
                        if origin is None or origin in free:
                            return "it writes to an input that is no constant"
        elif node.op == "output":
            results = node.args[0]
            for r in results if isinstance(results, (tuple, list)) else (results,):
                if isinstance(r, torch.fx.Node):
                    origin = _origin(r)
                    if origin is None or origin.op == "placeholder":
                        return "a result is (a view of) an input"
                elif r is not None:
                    return "a result that is no tensor"
        elif node.op != "placeholder":
            return f"a {node.op} node"
    return None


class _Bound:
    """The callable of a region's inputs that are no constants, for one binding of the constants."""

    def __init__(self, compiled, constants, at, total, sightings, places):
        self.compiled = compiled
        self.constants = list(constants)
        self.at = at
        self.rest = [i for i in range(total) if i not in set(at)]
        self.total = total
        self.sightings, self.places = sightings, places
        self.state = 0  # 0: not run yet; 1: ran once; 2: recorded; -1: no graph
        self.graph = None
        self.fixed = []
        self.results = None
        self.written = []
        # Recordings that read the inputs where they are, by where the inputs are (see _in_place).
        self.in_place = {} if places else None
        self.seen = {}

    def _arguments(self, inputs):
        args = [None] * self.total
        for i, c in zip(self.at, self.constants):
            args[i] = c
        for i, x in zip(self.rest, inputs):
            args[i] = x
        return args

    def _record(self, inputs):
        versions = [c._version for c in self.constants]
        self.fixed = [x.clone() for x in inputs]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.results = self.compiled(*self._arguments(self.fixed))
        self.graph = graph
        # The constants the graph writes: every replay is a write, as the compiled code's is.
        self.written = [c for c, v in zip(self.constants, versions) if c._version != v]

    def _in_place(self, key, inputs):
        """A recording that reads the inputs where they are now, for the calls whose inputs are there again (a
        caller that hands the same tensors in turn): no copy in front of the replay. It reads whatever is at
        those addresses when it is replayed, which is the call's inputs: the key is their addresses, and their
        shapes, strides and dtypes are the region's. None where it cannot be recorded."""
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                results = self.compiled(*self._arguments(inputs))
        except Exception:
            torch.cuda.synchronize()
            self.in_place = None
            return None
        self.in_place[key] = made = (graph, results)
        return made

    def __call__(self, *inputs):
        if self.state == 2:
            fixed = self.fixed
            for f, x in zip(fixed, inputs):
                if (
                    x.shape != f.shape
                    or x.dtype != f.dtype
                    or x.device != f.device
                    or x.stride() != f.stride()
                ):
                    return self.compiled(*self._arguments(inputs))
            recorded = self.in_place
            if recorded is not None:
                key = tuple([x.data_ptr() for x in inputs])
                hit = recorded.get(key)
                if hit is None:
                    # Inputs that came back to one place a few times get a recording of their own, a few places.
                    seen = self.seen
                    count = seen.get(key, 0) + 1
                    if count >= self.sightings and len(recorded) < self.places:
                        seen.pop(key, None)
                        hit = self._in_place(key, inputs)
                    else:
                        if len(seen) >= 64:
                            seen.clear()
                        seen[key] = count
                if hit is not None:
                    hit[0].replay()
                    if self.written:
                        torch.autograd.graph.increment_version(self.written)
                    return hit[1]
            for f, x in zip(fixed, inputs):
                f.copy_(x)
            self.graph.replay()
            if self.written:
                torch.autograd.graph.increment_version(self.written)
            return self.results
        if self.state == 1:
            try:
                self._record(inputs)
                self.state = 2
            except Exception:
                self.state, self.graph, self.results = -1, None, None
                torch.cuda.synchronize()
            else:
                return self(*inputs)
        elif self.state == 0:
            self.state = 1
        return self.compiled(*self._arguments(inputs))


class OneCudaGraph:
    """The block pass ``one_cuda_graph`` returns."""

    name = "one_cuda_graph"

    def __init__(self, config: Any = None, sightings: int = 3, places: int = 8) -> None:
        if config is not None and not isinstance(config, dict):
            raise ValueError(
                f"config={config!r}: config is a dict of torch._inductor.config patches, or None"
            )
        self.config = dict(config or {})
        self.sightings = between("sightings", sightings, 1, 1000)
        self.places = between("places", places, 0, 64)
        self.stock = torch.vm.passes.Inductor(
            {**self.config, "triton.cudagraphs": True}
        )
        # How many regions this pass lowered to one bound CUDA graph, and how many it gave to the stock pass.
        self.bound, self.given = 0, 0

    def step_begin(self) -> None:
        self.stock.step_begin()

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        from torch._inductor.compile_fx import compile_fx

        inputs = raw(gm)
        names = [p.name for p in gm.graph.find_nodes(op="placeholder")]
        const_names = set(gm.meta.get("vm_const_inputs", ()))
        why = _takes(gm, inputs, const_names)
        if why is None and not any(n in const_names for n in names):
            why = "no constants"
        if why is not None:
            self.given += 1
            note(
                gm,
                f"the region goes to vm.passes.Inductor with CUDA graphs, not to one bound CUDA graph: {why}",
            )
            return self.stock(gm, input_types)
        patches = {**self.config, "triton.cudagraphs": False}
        compiled = compile_fx(below_autocast(gm), inputs, config_patches=patches)
        if not callable(compiled):
            raise TypeError(
                f"compile_fx gave a {type(compiled).__name__}, not a callable"
            )
        at = [i for i, n in enumerate(names) if n in const_names]
        total = len(names)
        sightings, places = self.sightings, self.places

        def bind(constants: Any) -> _Bound:
            return _Bound(compiled, constants, at, total, sightings, places)

        self.bound += 1
        note(
            gm,
            f"one CUDA graph bound to {len(at)} constant(s) of the region runs what Inductor compiled; the other {total - len(at)} input(s) are copied in, or read where they are once they came back to one place {sightings} time(s), for up to {places} place(s) (sightings={sightings}, places={places})",
        )
        return lower_to(gm, bind=bind)

    def __repr__(self) -> str:
        return f"one_cuda_graph({self.config!r}, sightings={self.sightings}, places={self.places})"


def one_cuda_graph(
    config: Any = None, sightings: int = 3, places: int = 8
) -> OneCudaGraph:
    """The block pass that lowers a region to Inductor's code run by one
    CUDA graph bound to the region's constants (see the module).
    ``config`` patches ``torch._inductor.config`` while it compiles."""
    return OneCudaGraph(config, sightings, places)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.one_cuda_graph.one_cuda_graph",
            "needs": "a lowering: one recorded graph bound to the weights and to what the region writes",
            "knobs": {
                "config": "patches of torch._inductor.config while the graph is compiled (default None)",
                "sightings": "calls with the inputs at one place before that place gets a recording that reads them where they are, 1 to 1000 (default 3)",
                "places": "how many places get such a recording, 0 to 64; 0: the inputs are always copied in (default 8)",
            },
            "regime": "a region that reads its weights and writes a cache among its constants, called with inputs that come back at a few addresses; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): a replay costs the host about 14 us; with places=0 (the input copied in on every call) 1,173 us a step",
            "guard": "takes a region only if it is a forward graph of dense CUDA tensors on one device with fixed shapes, without gradients, whose writes to inputs are writes to its constants and whose results are no views of inputs; every other region goes to vm.passes.Inductor with CUDA graphs, with a row; measured by torch.vm.trial of this pass alone on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 1.1 x the operators' on the logits and 1.5 x on a new cache row, median 0.7 (Inductor's code alone, no kernel of this package)",
            "example": "library_decode one_cuda_graph",
        }
    ]
)
