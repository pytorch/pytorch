# mypy: allow-untyped-defs
"""torch.vm's own passes.

Each is a callable whose signature says its kind, like any pass: a cfg pass
takes ``(cfg)``, a block pass ``(gm, input_types)``.

The VM's optimizer (``Split``, ``PinCalls``, ``UseAten``, ``LiftGuard``, and
the opt-in ``Elide``) and region formation (``PureCalls``, ``Spans``,
``Regions``, ``BypassCold``) run inside the executor; their cfg passes select
and configure them. ``Autograd`` and ``Partition`` mark where block passes stop
seeing a block's forward and start seeing its joint graph, then its forward
and backward graphs. ``Inductor`` is a block pass that compiles the graph;
``InductorSegments`` compiles a block that the graph repeats once.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch
from torch.vm._cfg import Cfg
from torch.vm._examples import raw
from torch.vm._graph import below_autocast, lower_to, note


__all__ = [
    "Autograd",
    "BypassCold",
    "Effects",
    "Elide",
    "Inductor",
    "InductorSegments",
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
    "scale_query_only",
    "split_addmm",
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
    """From call ``at``, runs code that has no regions on CPython. Where a
    later trace finds an instruction that no region holds after all, the
    function's code is planned again with its regions ending there; that
    takes the bypass back (every code of the function is planned and
    traced as in its first calls), and it is done again as many calls
    later as the first one came after the function's first call."""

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
    ``torch._inductor.config`` while it compiles. ``min_operators=N`` leaves
    a forward graph with fewer than N operators as it is: its region runs
    the program's operators, nothing is compiled for it or for its variants
    (the glue around a large region, entered with other sizes on every call)
    and nothing is copied out of it.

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
    - An exception that depends on the values an operator is handed (an
      index out of range): where nothing reads the operator's result
      (``w.index_select(0, i)`` as a statement) Inductor compiles no such
      operator and the block returns, and where something does, the error
      is the compiled kernel's own (on the CPU a ``RuntimeError`` where
      eager raises an ``IndexError``).
    - A legacy default tensor type other than the CPU's float
      (``torch.set_default_tensor_type``) is no part of the state a
      compiled block is kept for: one compiled under another type is run
      under this one, and ``torch.ones(8)`` is made where it was then."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        min_operators: int = 0,
        **options: Any,
    ) -> None:
        if type(min_operators) is not int or min_operators < 0:
            raise ValueError(
                f"min_operators is a number of operators, 0 or more; got {min_operators!r}"
            )
        self.config = {**(config or {}), **options}
        # A forward graph with fewer operators than this is left as it is:
        # its region runs the program's operators (no compile for each of
        # its variants, no copies of its results).
        self.min_operators = min_operators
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
        if stage == "forward" and self.min_operators:
            operators = sum(
                1
                for node in gm.graph.nodes
                if node.op in ("call_function", "call_method", "call_module")
            )
            if operators < self.min_operators:
                note(
                    gm,
                    f"{operators} operators, fewer than min_operators={self.min_operators}: runs as traced",
                )
                return gm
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
            if self.min_operators:
                return f"Inductor(min_operators={self.min_operators})"
            return "Inductor()"
        runs = self.patches()
        if self.config.get(_WRITES_INPUTS) and not runs[_WRITES_INPUTS]:
            # What compiles is not what was asked for.
            return f"Inductor({runs!r}: {_WRITES_INPUTS} was asked for and is off, since with CUDA graphs a graph that writes to an input runs without them)"
        return f"Inductor({self.config!r})"


class InductorSegments(Inductor):
    """``Inductor`` for a graph that repeats a block (the layers of a
    model, the steps of a loop made in one region): the graph is cut into
    consecutive pieces, each DISTINCT piece is compiled by Inductor once,
    and the region runs the pieces in the graph's order. A build pays for
    one layer where ``Inductor`` pays for all of them, a second region with
    the same block (the next steps of a decoding loop; a candidate of
    ``vm.trial`` that edits another part) pays for what is new, since the
    compiled pieces are remembered per process (``compiled`` and
    ``remembered`` count this pass's).

    Where to cut is found on the graph alone (torch/vm/_segments.py): node
    ``i + p`` is the shift of node ``i`` when it calls the same operator
    with the same literals on values of the same sizes, strides, dtype and
    device and each tensor it takes is the shift of the other's, or the
    very same one, or a weight of the same kind. Whether two pieces are
    one compiled function is decided by nothing but the equality of what
    they are compiled from, so a cut in the wrong place costs sharing and
    never a value. A block's weights and buffers are INPUTS of its
    function, read and written in place where they are.

    What a cut costs: Inductor fuses no kernel across it, and each piece
    is a call from Python where no CUDA graph replays them (about 45
    microseconds a piece on a GPU), so a block has ``nodes`` nodes or more
    (8 unless said: fewer hold fewer kernels than the call costs, and two
    neighbours that are alike are no repeat). ``vm.explain``
    has a row with the nodes, the pieces, how many were compiled and how
    many kernel calls Inductor's code makes; ``whole=True`` compiles the
    whole graph too and adds its count (for a measurement: it costs the
    whole build). Measure the step.

    What is the same as under ``Inductor``: the region's entry checks,
    its results (handed out by the region as for any lowering), the order
    of its writes, the version counters of what it writes (one write per
    call for the tensors over one memory, whichever pieces write it), and,
    with CUDA graphs asked for as the last block pass, ONE recording over
    all pieces by the pass's own recorder (torch/vm/_replay.py), which
    reads the static inputs where they are. Not the same: a result may
    differ in its last bits where a kernel that Inductor fused across a
    cut contracted a multiplication and an addition; and when an operator
    raises in the middle of a call, the pieces in front of it have made
    their writes, as eager has, where the whole lowering has made none.

    Lowered whole, exactly as ``Inductor`` lowers it, with the reason as a
    row of ``vm.explain``: a graph without a repeat of ``at_least``
    blocks of ``nodes`` nodes; one that draws numbers (compiled piece by
    piece, Inductor would draw its seeds once per piece and leave the
    generator elsewhere); one with a call that is no operator, an input
    that is no tensor, or that may need gradients; one where every place
    between two blocks is crossed by a value that is written behind it,
    or where a block that writes a memory would be handed two tensors
    over it; one where a piece would hand on what may be a copy of what
    an input held in front of the piece's own write to it (``old =
    table[1] + 0`` and then ``table.add_(1)``: Inductor may hand back the
    table's memory for ``old``, with the write in it, and nothing done
    after the piece returned can undo that) and the piece cannot be cut
    once more in front of the write, which is what the pass does where
    it can (the piece with the copy then only reads the table); any
    stage but the forward;
    and, with CUDA graphs asked for on a CUDA device, a region the pass's
    own recorder does not run (see ``Inductor``), one with a result that
    is a view of an input that is not static (a recording reads a copy of
    such an input, and the result is handed out in the input's memory),
    or a piece for which Inductor finds a reason against CUDA graphs.

    ``compile(gm)`` is for a lowering that runs the compiled graph itself
    (one CUDA graph bound to the constants, ``vm.lower_to(gm, bind=...)``):
    the function of all of ``gm``'s inputs, as ``compile_fx`` returns one,
    made of the pieces, without CUDA graphs."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        at_least: int = 2,
        nodes: int | None = None,
        whole: bool = False,
        **options: Any,
    ) -> None:
        from torch.vm._segments import NODES

        super().__init__(config, **options)
        nodes = NODES if nodes is None else nodes
        for name, count in (("at_least", at_least), ("nodes", nodes)):
            if type(count) is not int or count < 1:
                raise ValueError(
                    f"InductorSegments: {name} is a count of 1 or more, not {count!r}"
                )
        self.at_least = at_least
        self.nodes = nodes
        self.whole = whole
        # Pieces this pass had compiled, and distinct pieces it found
        # compiled; graphs it lowered in pieces, and graphs it lowered whole.
        self.compiled = self.remembered = 0
        self.in_pieces = self.whole_graphs = 0

    def compile(
        self, gm: torch.fx.GraphModule, inputs: list[Any] | None = None
    ) -> Callable:
        """The function of all of ``gm``'s inputs (the traced run's, or
        ``inputs``), compiled piece by piece without CUDA graphs, or by
        ``compile_fx`` whole where the graph is not cut."""
        from torch._inductor.compile_fx import compile_fx

        given = raw(gm) if inputs is None else list(inputs)
        patches = {**self.config, "triton.cudagraphs": False}
        made = self._stitched(gm, given, patches)
        if made is not None:
            return made[0]
        return _callable(compile_fx(below_autocast(gm), given, config_patches=patches))

    def _stitched(self, gm, inputs, patches, record=False):
        """The graph's function made of pieces, with the plan it was cut
        by and whether it is to be recorded; or None with the reason
        noted. ``record``: one CUDA graph over all pieces is asked for."""
        from torch.vm import _stitch
        from torch.vm._segments import cut

        if gm.meta.get("vm_stage", "forward") != "forward":
            plan: Any = f"it is the {gm.meta['vm_stage']} graph, not a forward graph"
        else:
            plan = cut(gm, inputs, self.at_least, self.nodes)
        if isinstance(plan, str):
            self.whole_graphs += 1
            note(gm, f"lowered whole, as vm.passes.Inductor lowers it: {plan}")
            return None
        unmarked = [
            a.name
            for a in plan.written
            if "_dynamo_static_input_type" not in a.meta.get("tensor_dict", {})
        ]
        copied = [
            f"{result.name} is a result and a view of {a.name}"
            for result, a in plan.views
            if "_dynamo_static_input_type" not in a.meta.get("tensor_dict", {})
        ]
        if record and copied:
            # The whole lowering hands such a result out in the input's
            # memory; one recording over the pieces would hand it out in
            # the recording's copy of the input.
            self.whole_graphs += 1
            note(
                gm,
                f"lowered whole, as vm.passes.Inductor lowers it: {copied[0]}, an input that one recording over the pieces reads a copy of",
            )
            return None
        # Inductor compiles a graph that writes to an input that is not
        # static without CUDA graphs: so are the pieces.
        probed = record and not unmarked
        stitched = _stitch.lower(gm, inputs, plan, patches, probed)
        self.in_pieces += 1
        self.compiled += stitched.report.compiled
        self.remembered += stitched.report.remembered
        said = f"lowered in pieces: {stitched.report}"
        if self.whole:
            calls = _stitch.whole_calls(gm, inputs, patches)
            said += f", where the code for the whole graph makes {'an unknown number' if calls is None else calls}"
        if record and unmarked:
            said += f"; without CUDA graphs, as under vm.passes.Inductor, since it writes to {unmarked[0]}, an input that is not static"
        note(gm, said)
        return stitched, plan, probed

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        from torch.vm import _stitch

        inputs = raw(gm)
        if not all(isinstance(x, torch.Tensor) for x in inputs):
            self.whole_graphs += 1
            note(
                gm,
                "lowered whole, as vm.passes.Inductor lowers it: an input is no tensor",
            )
            return super().__call__(gm, input_types)
        record = self.cuda_graphs() and any(x.is_cuda for x in inputs)
        if record and not (
            gm.meta.get("vm_last_pass") and self._own_graph(inputs) is not None
        ):
            self.whole_graphs += 1
            note(
                gm,
                "lowered whole, as vm.passes.Inductor lowers it: CUDA graphs are asked for, and the pass records one over its pieces only as the last block pass, with grad mode off, for strided tensors of one CUDA device",
            )
            return super().__call__(gm, input_types)
        made = self._stitched(gm, inputs, self.patches(), record)
        if made is None:
            return super().__call__(gm, input_types)
        stitched, plan, probed = made
        if not probed:
            return lower_to(gm, stitched)
        made = _stitch.recorder(gm, plan, stitched)
        if isinstance(made, str):
            note(
                gm, f"lowered whole after all, as vm.passes.Inductor lowers it: {made}"
            )
            self.in_pieces -= 1
            self.whole_graphs += 1
            return super().__call__(gm, input_types)
        replay, written = made
        self.compiled_with_cuda_graphs = True
        self.own_graphs += 1

        def recorded_pieces(*args):
            # A replay runs none of the code that counts a write: each
            # input the pieces write counts one write per call, as the
            # whole lowering's does, whether this call replayed or not.
            before = [args[i]._version for i in written]
            out = replay(list(args))
            for i, v in zip(written, before):
                # One by one: two of them may share a counter.
                if args[i]._version == v:
                    torch.autograd.graph.increment_version(args[i])
            return out

        return lower_to(gm, recorded_pieces)

    def __repr__(self) -> str:
        return super().__repr__().replace("Inductor(", "InductorSegments(", 1)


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


def _dense_float(node: Any) -> torch.Tensor | None:
    """What the graph knows of ``node`` where it is a strided tensor of a
    real floating point dtype; else None."""
    known = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if not isinstance(known, torch.Tensor) or known.layout != torch.strided:
        return None
    return known if known.dtype.is_floating_point else None


def split_addmm(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Writes each ``aten.addmm(bias, x, w)`` (``beta`` and ``alpha`` 1) as
    the product and the bias apart: ``aten.mm(x, w) - (-bias)``, which is
    ``mm(x, w) + bias`` exactly. On a GPU ``addmm`` is two launches that
    nothing is fused with (the bias is copied into the result, then the
    product is added to it), while the sum is a pointwise operator that a
    compiler behind this pass (``Inductor``) fuses into the kernels of
    whatever reads it: one launch less per linear layer, which is what a
    decode step of a few rows is made of. Inductor does this itself where
    every reader of the sum is pointwise, and puts ``add(mm(x, w), bias)``
    back into an ``addmm`` where one is not (a write into a cache, a
    reduction), although it fuses the sum into those kernels as well; the
    subtraction of the negated bias is the form it leaves alone. The sum is
    rounded after the product instead of with it (the last bit may differ).

    What stays as it is: an ``addmm`` with other factors; one whose result
    an operator of the graph writes in place; one whose three tensors the
    graph does not know as strided tensors of one real floating point dtype
    (a sparse operand, integers, a complex dtype: the product alone has
    another meaning or another type there)."""
    aten = torch.ops.aten
    split = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not aten.addmm.default:
            continue
        if len(node.args) != 3 or any(
            node.kwargs.get(k, 1) != 1 for k in ("beta", "alpha")
        ):
            continue
        if any(set(node.kwargs) - {"beta", "alpha"}):
            continue
        if any(
            isinstance(getattr(u, "target", None), torch._ops.OpOverload)
            and u.target._schema.is_mutable
            for u in node.users
        ):
            continue
        known = [_dense_float(n) for n in (node, *node.args)]
        if any(k is None for k in known) or len({k.dtype for k in known}) != 1:
            continue
        bias, x, w = node.args
        with gm.graph.inserting_before(node):
            product = gm.graph.call_function(aten.mm.default, (x, w))
            negated = gm.graph.call_function(aten.neg.default, (bias,))
            total = gm.graph.call_function(aten.sub.Tensor, (product, negated))
        product.meta["val"] = total.meta["val"] = node.meta["val"]
        negated.meta["val"] = bias.meta["val"]
        node.replace_all_uses_with(total)
        gm.graph.erase_node(node)
        split += 1
    if split:
        gm.recompile()
        note(gm, f"split_addmm: {split} addmm written as mm and add")
    return gm


def scale_query_only(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Puts the scale of an attention on the query alone. Where
    ``scaled_dot_product_attention`` runs as its own operators it multiplies
    the query and the transposed keys by the same factor (the root of the
    scale) before their product, ``matmul(q * f, k.transpose(-2, -1) * f)``,
    which a region's graph has as a ``bmm`` of the two behind their
    ``expand`` and ``view``. A compiler behind this pass (``Inductor``) then
    writes a scaled copy of all the keys in front of the product; over a
    key-value cache, where the query is one position and the keys are every
    slot, that copy is most of what the attention moves. This writes the
    product as ``matmul(q * (f * f), k.transpose(-2, -1))``: the same scores,
    rounded in another order (the last bits may differ; a query so large
    that ``q * f * f`` leaves the dtype's range where ``q * f`` does not
    gives an infinite score where the operators give a finite one).

    Any ``bmm`` or ``matmul`` of that form is rewritten, ``(a * f) @ (b * f)``
    as ``(a * (f * f)) @ b``, where: both factors are the same node of no
    dimension, or the same number whose square is a normal number of the
    dtype; each scaled tensor is read by the product alone, through views
    that nothing else reads; and both tensors and both scaled tensors are
    known to the graph as strided tensors of one real floating point dtype
    (with integers, or a factor that changes the dtype, the unscaled
    operand would be of another type than the scaled one). What does not
    fit stays as it is."""
    aten = torch.ops.aten
    views = (
        aten.expand.default,
        aten.view.default,
        aten.reshape.default,
        aten._unsafe_view.default,
    )

    def scaled(node):
        """The node ``x * f`` behind ``node`` and its views, each read by
        one node only; else None."""
        while (
            isinstance(node, torch.fx.Node)
            and node.op == "call_function"
            and node.target in views
            and len(node.users) == 1
        ):
            node = node.args[0]
        if (
            not isinstance(node, torch.fx.Node)
            or node.op != "call_function"
            or node.target is not aten.mul.Tensor
            or len(node.args) != 2
            or node.kwargs
            or len(node.users) != 1
            or not isinstance(node.args[0], torch.fx.Node)
        ):
            return None
        return node

    def a_scalar(f, dtype) -> bool:
        if isinstance(f, torch.fx.Node):
            known = _dense_float(f)
            return known is not None and known.dim() == 0 and known.dtype == dtype
        if type(f) not in (int, float):
            return False
        limits = torch.finfo(dtype)
        return limits.tiny <= abs(float(f) * float(f)) <= limits.max

    moved = 0
    for node in list(gm.graph.nodes):
        if (
            node.op != "call_function"
            or node.target not in (aten.bmm.default, aten.matmul.default)
            or len(node.args) != 2
            or node.kwargs
        ):
            continue
        left, right = scaled(node.args[0]), scaled(node.args[1])
        if left is None or right is None or left is right:
            continue
        (q, f), (k, g) = left.args, right.args
        if isinstance(f, torch.fx.Node):
            same = f is g
        else:
            same = type(f) is type(g) and f == g
        known = [_dense_float(n) for n in (q, k, left, right)]
        if any(t is None for t in known) or len({t.dtype for t in known}) != 1:
            continue
        if not same or not a_scalar(f, known[0].dtype):
            continue
        with gm.graph.inserting_before(left):
            whole = (
                gm.graph.call_function(aten.mul.Tensor, (f, f))
                if isinstance(f, torch.fx.Node)
                else f * f
            )
            query = gm.graph.call_function(aten.mul.Tensor, (q, whole))
        if isinstance(whole, torch.fx.Node):
            whole.meta["val"] = f.meta["val"]
        query.meta["val"] = left.meta["val"]
        left.replace_all_uses_with(query)
        right.replace_all_uses_with(k)
        gm.graph.erase_node(left)
        gm.graph.erase_node(right)
        moved += 1
    if moved:
        gm.recompile()
        note(
            gm, f"scale_query_only: the scale of {moved} attention(s) put on the query"
        )
    return gm
