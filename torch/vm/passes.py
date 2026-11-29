# mypy: allow-untyped-defs
"""torch.vm's own passes.

Each is a callable whose signature says its kind, like any pass: a cfg pass
takes ``(cfg)``, a block pass ``(gm, input_types)``.

The VM's optimizer (``Split``, ``PinCalls``, ``UseAten``, ``LiftGuard``, and
the opt-in ``Elide``) and region formation (``PureCalls``, ``Spans``,
``Regions``, ``BypassCold``) run inside the executor; their cfg passes select
and configure them. ``Autograd`` and ``Partition`` mark where block passes stop
seeing a block's forward and start seeing its joint graph, then its forward
and backward graphs. ``Inductor`` is a block pass that compiles the graph.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch
from torch.vm._cfg import Cfg
from torch.vm._examples import raw
from torch.vm._graph import below_autocast, lower_to


__all__ = [
    "Autograd",
    "BypassCold",
    "Effects",
    "Elide",
    "Inductor",
    "LiftGuard",
    "OPTIMIZER",
    "Partition",
    "PinCalls",
    "PureCalls",
    "Regions",
    "Skip",
    "Spans",
    "Split",
    "ThreadRng",
    "UseAten",
    "static_parameters",
]


@dataclasses.dataclass(frozen=True)
class _Builtin:
    def __call__(self, cfg: Cfg) -> None:
        cfg.builtin[self.name] = self

    @property
    def name(self) -> str:
        return "".join(
            f"_{c.lower()}" if c.isupper() else c for c in type(self).__name__
        ).lstrip("_")


@dataclasses.dataclass(frozen=True)
class Split(_Builtin):
    """Splits blocks at calls that aren't pure, so the pure parts can be regions."""


@dataclasses.dataclass(frozen=True)
class Elide(_Builtin):
    """Inlines calls to Python functions whose runs only did torch ops."""


@dataclasses.dataclass(frozen=True)
class PinCalls(_Builtin):
    """Guards a call's callee by identity, so its target is known."""


@dataclasses.dataclass(frozen=True)
class UseAten(_Builtin):
    """Calls the aten op a torch call dispatched to, skipping the Python layer."""


@dataclasses.dataclass(frozen=True)
class LiftGuard(_Builtin):
    """Moves a version's checks to its entry."""


# Together, the executor's optimizer: in this version all of them run or none.
OPTIMIZER = ("split", "pin_calls", "use_aten", "lift_guard")


@dataclasses.dataclass(frozen=True)
class PureCalls(_Builtin):
    """Widens pure code through calls whose callees' runs were pure, one call
    level deeper per re-optimization; ``rounds`` re-optimizations run in the
    calls just before ``Regions`` starts observing.

    ``pure``: callables (functions, builtins, classes) every call of which is
    taken as one that only computes, without looking at what its runs did:
    ``PureCalls(pure=(inspect.signature,))``. A region's trace then runs such
    a call once and records the torch ops it runs; what it reads of the
    program's state is checked before the region runs, as for any call in a
    region. Only sound if the callable has no effect a later call would miss
    (it writes nothing that outlives it) and its result depends on nothing
    but its arguments and the state it reads."""

    rounds: int = 5
    pure: tuple[Callable, ...] = ()


@dataclasses.dataclass(frozen=True)
class Effects(_Builtin):
    """Lets a region hold the writes of its code to objects that outlive it:
    ``obj.attr = v`` (through whatever ``__setattr__`` the class has),
    ``d[k] = v``, ``lst[i] = v``, ``lst.append(v)``, ``s.add(v)`` and the
    deletions. The region's trace records each (the object, the operation,
    the value) and every run of the region does them again, in order, after
    its graph ran: no write is lost, and a run that raises has made none.
    Without this pass a region ends in front of such a write. It is in no
    list of this module: a list that wants it names it,
    ``(*vm.DEFAULT_PASSES, vm.passes.Effects())``."""


@dataclasses.dataclass(frozen=True)
class Spans(_Builtin):
    """Groups pure blocks across branches and loops into single-entry spans,
    each one region."""


@dataclasses.dataclass(frozen=True)
class Regions(_Builtin):
    """Records the types of each pure block's (and span's) inputs over the
    ``observe`` calls before call ``at``, then from call ``at`` traces each
    into a graph, runs the block passes on it and swaps the result in: a
    region for each state the place is traced in (a variant).

    A place whose variants differ by which object an argument is, or by the
    value of an int (the body of a loop over layers, a method called on each
    of them), keeps them by that key and finds the one for a call without
    asking the others. It holds up to ``variants`` per key, one per input
    specialization, and up to ``keys`` keys; a place without such a key holds
    ``variants``. Past either bound the code runs as it is."""

    variants: int = 16
    at: int = 24
    observe: int = 4
    keys: int = 128


@dataclasses.dataclass(frozen=True)
class BypassCold(_Builtin):
    """From call ``at``, runs code that has no regions on CPython."""

    at: int = 35


@dataclasses.dataclass(frozen=True, init=False)
class Skip(_Builtin):
    """Runs these functions, and everything they call, on CPython."""

    fns: tuple[Callable, ...]

    def __init__(self, *fns: Callable) -> None:
        object.__setattr__(self, "fns", fns)

    def __call__(self, cfg: Cfg) -> None:
        cfg.skip(*self.fns)


@dataclasses.dataclass(frozen=True)
class Autograd:
    """Differentiates each autograd unit (in this version, each region):
    block passes after it see the joint graph (forward and backward
    together), until ``Partition``. Regions that don't need gradients skip
    the passes between the two."""

    def __call__(self, cfg: Cfg) -> None:
        cfg.autograd = self


@dataclasses.dataclass(frozen=True)
class ThreadRng:
    """Threads the generator state through regions as an effect, so a
    recompute replays the same draws. Not implemented yet."""

    def __call__(self, cfg: Cfg) -> None:
        raise NotImplementedError("vm.passes.ThreadRng isn't implemented yet")


def _inductor_partition(joint, joint_inputs, **kwargs):
    from torch._functorch.partitioners import min_cut_rematerialization_partition
    from torch._inductor.fx_passes.joint_graph import joint_graph_passes

    joint_graph_passes(joint)
    return min_cut_rematerialization_partition(
        joint, joint_inputs, compiler="inductor", **kwargs
    )


@dataclasses.dataclass(frozen=True)
class Partition:
    """Splits each block's joint graph into forward and backward graphs, which
    block passes after it see one at a time. ``fn`` is an AOT Autograd
    partitioner; the default is Inductor's (its joint-graph passes, then the
    min-cut partitioner)."""

    fn: Callable | None = None

    def __call__(self, cfg: Cfg) -> None:
        cfg.partition = self

    def split(self, joint, joint_inputs, **kwargs):
        return (self.fn or _inductor_partition)(joint, joint_inputs, **kwargs)


def _callable(compiled: Any) -> Callable:
    """What compile_fx gave, which is a callable unless it was asked for
    something else (a list of output code, a weights file)."""
    if not callable(compiled):
        raise TypeError(f"compile_fx gave a {type(compiled).__name__}, not a callable")
    return compiled


_WRITES_INPUTS = "triton.cudagraph_support_input_mutation"


class Inductor:
    """Compiles the graph with Inductor and returns a graph that calls the
    result. Before ``Autograd`` (or without it), Inductor differentiates the
    block itself (AOT Autograd); after ``Partition``, it compiles the forward
    and backward graphs it's given. ``config`` patches
    ``torch._inductor.config`` while it compiles.

    With CUDA graphs, a graph that writes to one of its inputs in place
    runs without them, unless the input is a weight (a static input:
    ``static_parameters``), which a CUDA graph writes where it is. A CUDA
    graph runs on its own copy of any other input, and Inductor hands a
    call whose input is not 16-byte aligned a copy as well, when the input
    it compiled for was: what the graph writes stays in the copy. Without
    CUDA graphs Inductor copies such a write back. So the pass compiles
    with ``triton.cudagraph_support_input_mutation`` off whenever Inductor
    compiles with CUDA graphs (cuda_graphs: ``triton.cudagraphs`` in
    ``config``, or Inductor's own switch where ``config`` does not have the
    key), also where ``config`` asks for it: ``repr`` (and ``vm.explain``,
    which names a pass by it) then shows the config that runs, and says so.

    What Inductor returns is taken for the block's values, not for where
    they are (a CUDA graph's results lie in memory its next replay writes
    again; ``x * 1`` comes back as ``x``): a region hands out each result
    that the program has in memory of its own as a copy, made on every
    call. The copy is paid per region that runs.

    Who runs the CUDA graph. Since every result is copied out, nothing a
    graph returned is alive when the next one runs, which is what
    Inductor's tree of CUDA graphs is for. So a block compiled with grad
    mode off, on strided tensors of one CUDA device, runs a CUDA graph the
    pass records itself (torch/vm/_replay.py, through Inductor's
    ``cudagraph_policy``; ``own_graphs`` counts them): the weights are read
    where they are, the other inputs are copied in, the graph is replayed.
    Inductor's tree runs every other block as before: one compiled with
    grad mode on (a backward may be pending), one that writes to an input
    that is no weight, any under a ``config`` that has ``cudagraph_policy``
    or ``graph_partition``, and every block of a list in which a block pass
    stands behind this one (the pass's own graph returns the same tensors on
    every call, for a region to copy; a pass that wraps the lowering and
    calls it twice would read the first results after the second call wrote
    them, and the tree keeps them apart). A block of the pass's own
    is compiled without ``graph_partition``, so one with an operator that
    no capture can hold is compiled a second time, as before.

    Measured on one machine, on a GPU, under ``torch.no_grad()``, against
    the same list handing out what Inductor returned (no copies; wrong for
    a result the program keeps). A function that is one region (four
    ``Linear`` layers on a batch of 64): 165 microseconds a call then, 178
    with the copies under Inductor's tree, 144 with the pass's own graph.
    A function of thirty small regions: 1.61 milliseconds, 3.30 and 1.76
    (5 microseconds more per region than without copies). With grad mode
    on, the tree's numbers hold. In memory, the recordings of a thread
    share one pool, which stays reserved, and keep nothing allocated
    between calls: a BERT's peak was what it was under the tree (233 MB;
    462 MB reserved), a decode loop's the same (1,251 MB).

    The copy is in pinned memory where the program's result is, has the
    version counter the program's writes in place leave, and the sizes,
    strides, offset, dtype, device and history of what Inductor returned.
    What a block that Inductor compiled does not keep of eager's, with or
    without CUDA graphs:

    - The view relation of a result to a tensor the block made: ``z[:2]``
      is handed out as no view (``_is_view()`` is False and there is no
      ``_base`` the program could reach). Results that are views of each
      other keep their relation: such a block is not compiled, and runs as
      traced. So does a block with a result that has the conjugate or the
      negative bit (``torch.conj(y)``): a CUDA graph hands such a result
      back without the bit, as other values.
    - Autograd's "modified by an inplace operation" error for a write in
      place to a result before its backward, which eager raises where the
      operator that made the result saved it for its backward (``exp``,
      ``tanh``): the backward reads what Inductor saved, not the copy, and
      the gradient is that of the program as written. The ``grad_fn`` of a
      result is the copy's.
    - The numbers drawn from the default generator (``torch.rand``,
      ``torch.randn_like``, ``dropout`` in training): they are Inductor's,
      not the ones eager draws after the same ``torch.manual_seed``.
    - The version counter of an input the block writes in place: it counts
      Inductor's writes (one where the program wrote three times).
    - A legacy default tensor type other than the CPU's float
      (``torch.set_default_tensor_type``) is no part of the state a
      compiled block is kept for: one compiled under another type is run
      under this one, and ``torch.ones(8)`` is made where it was then."""

    def __init__(self, config: dict[str, Any] | None = None, **options: Any) -> None:
        self.config = {**(config or {}), **options}
        # Whether this pass has compiled a graph with CUDA graphs: each call
        # of the VM's function is then a step of theirs (step_begin).
        self.compiled_with_cuda_graphs = False
        # How many graphs it compiled whose CUDA graph it runs itself
        # (_own_graph), not Inductor's tree.
        self.own_graphs = 0

    def cuda_graphs(self) -> bool:
        """Whether Inductor compiles with CUDA graphs under this pass, as
        things are now: what ``config`` has for ``triton.cudagraphs``, else
        Inductor's own config (``TORCHINDUCTOR_CUDAGRAPHS=1`` in the
        environment, ``torch._inductor.config.triton.cudagraphs = True``),
        which a patch without the key leaves as it is."""
        if "triton.cudagraphs" in self.config:
            return bool(self.config["triton.cudagraphs"])
        from torch._inductor import config

        return bool(config.triton.cudagraphs)

    def patches(self) -> dict[str, Any]:
        """What Inductor's config is patched with while this pass compiles."""
        if not self.cuda_graphs():
            return dict(self.config)
        # Inductor's own switch: with it off, a graph that writes to an
        # input that is not static is compiled without CUDA graphs.
        return {**self.config, _WRITES_INPUTS: False}

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        from torch._inductor import config
        from torch._inductor.compile_fx import compile_fx, compile_fx_inner

        stage = gm.meta.get("vm_stage", "forward")
        inputs = raw(gm)
        if stage == "joint":
            raise TypeError(
                "Inductor can't compile a joint graph: put it after vm.passes.Partition()"
            )
        patches = self.patches()
        if self.cuda_graphs():
            self.compiled_with_cuda_graphs = True
        if stage == "forward" and any(isinstance(x, float) for x in inputs):
            return _compile_without_floats(gm, inputs, patches)
        if stage == "forward":
            # The pipeline says whether a region's function is all that
            # calls what this returns (_pipeline.py _apply); unsaid: no.
            last = gm.meta.get("vm_last_pass", False)
            own = self._own_graph(inputs) if last else None
            if own is not None:
                # Without partitioning: with a policy set Inductor leaves an
                # operator that no capture can hold to the partitions, which
                # a policy is not asked for.
                mine = {**patches, "cudagraph_policy": own, "graph_partition": False}
                compiled = compile_fx(below_autocast(gm), inputs, config_patches=mine)
                if own.took is not None and not own.left:
                    self.own_graphs += 1
                    return lower_to(gm, _callable(compiled))
                # Inductor found a reason against CUDA graphs, or a graph
                # that is its tree's: compiled as without a policy.
            compiled = compile_fx(
                below_autocast(gm), inputs, config_patches=patches or None
            )
            return lower_to(gm, _callable(compiled))
        with config.patch(patches):
            boxed = compile_fx_inner(
                gm,
                inputs,
                is_backward=stage == "backward",
                is_inference=stage == "inference",
            )

        def inductor(*args):
            return boxed(list(args))

        return lower_to(gm, inductor)

    def _own_graph(self, inputs: list[Any]) -> Any:
        """The policy (torch/vm/_replay.py) under which Inductor compiles a
        graph whose CUDA graph this pass runs itself, without Inductor's
        tree; None where the tree stays. It is the pass's own for a graph
        that makes no autograd history (grad mode is off, and a region is
        entered only in the grad mode of its compile) on strided tensors of
        one CUDA device, unless ``config`` or Inductor's own config says how
        CUDA graphs are run or partitioned. The caller asks only for the
        last block pass of a list."""
        from torch._inductor import config

        if not self.cuda_graphs() or torch.is_grad_enabled():
            return None
        if "cudagraph_policy" in self.config or "graph_partition" in self.config:
            return None
        if config.cudagraph_policy is not None or not inputs:
            return None
        devices = set()
        for x in inputs:
            if not isinstance(x, torch.Tensor) or x.layout is not torch.strided:
                return None
            devices.add(x.device)
        if len(devices) != 1 or devices.pop().type != "cuda":
            return None
        from torch.vm._replay import Policy

        return Policy()

    def step_begin(self) -> None:
        # CUDA graph trees start a new step on each Dynamo frame; regions
        # aren't Dynamo frames, so each call of the VM's function is one.
        if self.compiled_with_cuda_graphs:
            torch.compiler.cudagraph_mark_step_begin()

    def __repr__(self) -> str:
        if not self.config:
            return "Inductor()"
        runs = self.patches()
        if self.config.get(_WRITES_INPUTS) and not runs[_WRITES_INPUTS]:
            # What compiles is not what was asked for.
            return f"Inductor({runs!r}: {_WRITES_INPUTS} was asked for and is off, since with CUDA graphs a graph that writes to an input runs without them)"
        return f"Inductor({self.config!r})"


def _compile_without_floats(
    gm: torch.fx.GraphModule, inputs: list[Any], config: dict[str, Any]
) -> torch.fx.GraphModule:
    """Inductor on a graph with float inputs: specialized on their values
    (see vm.specialize_floats), then compiled without them; outputs the
    folding made constants are put back around the compiled call."""
    from torch._inductor.compile_fx import compile_fx
    from torch.vm._graph import copy_graph_module, specialize_floats
    from torch.vm._guards import guard_node

    special = specialize_floats(gm, inputs)
    inner = copy_graph_module(special)
    for node in list(inner.graph.find_nodes(op="call_function", target=guard_node)):
        node.replace_all_uses_with(node.args[0])
        inner.graph.erase_node(node)
    keep = [i for i, x in enumerate(inputs) if not isinstance(x, float)]
    for i, ph in enumerate(list(inner.graph.find_nodes(op="placeholder"))):
        if i not in keep:
            inner.graph.erase_node(ph)
    out = next(iter(inner.graph.find_nodes(op="output")))
    results = out.args[0]
    seq = isinstance(results, (list, tuple))
    items = list(results) if seq else [results]
    nodes = [k for k, x in enumerate(items) if isinstance(x, torch.fx.Node)]
    out.args = ([items[k] for k in nodes],)
    inner.recompile()
    kept, patches = [inputs[i] for i in keep], dict(config) or None
    code = compile_fx(below_autocast(inner), kept, config_patches=patches)
    compiled = _callable(code)

    def inductor(*args):
        got = iter(compiled(*[args[i] for i in keep]))
        made = [next(got) if k in nodes else x for k, x in enumerate(items)]
        if not seq:
            return made[0]
        return tuple(made) if isinstance(results, tuple) else list(made)

    lowered = lower_to(special, inductor)
    for ph, special_ph in zip(
        lowered.graph.find_nodes(op="placeholder"),
        special.graph.find_nodes(op="placeholder"),
    ):
        for user in special_ph.users:
            if user.target is guard_node:
                from torch.vm._guards import guard

                guard(lowered, ph, *user.meta["vm_checks"])
    lowered.recompile()
    return lowered


def static_parameters(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Marks a block's weights as static inputs, so Inductor's CUDA graphs read
    them in place rather than copying them on every replay (sound: a region
    passes the same weight tensors on every call, and an optimizer updates
    them in place). AOT Autograd reads static inputs off a Dynamo graph's
    metadata, so this gives the graph that metadata."""
    from torch._dynamo.source import LocalSource

    gm.meta["dynamo_compile_id"] = None
    # Not through Module.__setattr__, which is typed for modules and tensors.
    vars(gm)["_param_name_to_source"] = {}
    for i, (node, t) in enumerate(
        zip(gm.graph.find_nodes(op="placeholder"), input_types)
    ):
        node._dynamo_source = LocalSource(f"vm_input_{i}")
        if t.is_const:
            node.meta.setdefault("tensor_dict", {})["_dynamo_static_input_type"] = (
                "unguarded"
            )
    return gm
