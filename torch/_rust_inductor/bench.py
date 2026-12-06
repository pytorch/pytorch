# mypy: allow-untyped-defs
"""A region as a workbench: what it runs is one object that can be taken out
and put back, and on request the region keeps the inputs of its next runs,
so that a candidate is tried and proved on calls the program made
(torch/vm/_trial.py) without the program being built again.

``Bench``: one per region, made where the region is (``_region_of_graph``)
and alive as long as the region's function is. ``Bench.form`` is what the
function runs, read once per entry; ``Bench.keeping`` is None, or a weak
reference to the ``Keeping`` of the one trial that asked for entries. What a
region that no trial asks about pays: one read of each per entry.

``Form``: what a region runs for its graph, with what its function has to
do around the call (where the results go, the autocast keys, the inputs it
hands over detached).

``Keeping`` and ``Entry``: an entry is one call that passed every check of
the region, taken in front of its run. It holds

- the call's inputs that the replay may read where they are: the program's
  own tensor objects, each with its key (exec/tensor_key.rs) and its version
  counter, and the floats. Of the constants the region reads (its weights)
  only the version counters: the region holds the tensors;
- for every storage that a run of the region's recorded operators may
  write (``Bench.writes``), and with ``copy`` for every storage of an
  input, ONE copy of the storage, taken before the run, and of each tensor
  in it what a tensor over the copy needs (dtype, sizes, strides, offset).

THE BOUND: ``limit`` entries. An entry keeps its inputs alive and owns the
copies; nothing else. The ``Keeping`` is owned by the trial alone, so the
entries go when the trial lets go of it or dies.

AN ENTRY IS USED ONLY IN THE STATE THE PROGRAM HAD (``Entry.stale``): every
tensor a replay reads where it is must have the version counter it had at
the entry, an input also its key and the digest of its storage's bytes
(``storage_sum``, taken at the entry: what tells a write that moves no
version counter, ``x.data.copy_()``, ``x.numpy()[:] =``, C code, and all
that tells of a tensor that counts no versions, an inference tensor).
``storage_sum`` says which writes that digest does not find.

A REPLAY (``Entry.dry``, ``run``) hands a form, for every copied storage, a
tensor over a scratch storage of the trial's that is filled from the
entry's copy before each run: the same dtype, sizes, strides and offset,
tensors of one storage in one storage. Everything else is handed as the
program holds it. The scratch stays where it is from run to run, so what
records a graph for the addresses it is called with records once. A form
that is bound to the region's constants cannot be handed a constant over
scratch: of a copied storage that holds a constant (``Entry.shared``) it
is handed the program's own tensors, with the entry's state put into the
program's memory for the run and taken out behind it
(torch/vm/_inplace.py); the entry keeps the inputs of such a storage as
the objects they are.

WHAT IS REMEMBERED (``Bench.remembered``, ``Bench.outputs``): the form a
candidate was lowered to, by the candidate's passes as objects, and what
each block pass made of each graph it was handed; torch/vm/_trial.py and
torch/vm/_pipeline.py say when each is used again.

``pass_graph`` and ``lower``: the region's traced graph as block passes
are handed it, and what a list of block passes makes of it (the same
``Pipeline`` call a trace's close makes), as a ``Form``.
"""

import copy
import dataclasses
import time
from typing import Any

import torch
import torch.fx

from . import results as _results, stays as _stays


class Refused(Exception):
    """Why a region, an entry or a candidate cannot be tried: the sentence
    the user reads."""


# Whether the tensors a replay is handed as the program holds them are held
# to the digest of their bytes (``storage_sum``): the inputs from their
# entry, the constants from the moment the trial was made.
SUMS = True
# For tests and reports: how often a candidate was lowered, and how often a
# lowered form or a pass's output was used again.
counts = {"lowered": 0, "remembered": 0, "outputs": 0}
# How many lowered forms a region remembers.
REMEMBERED = 4


@dataclasses.dataclass(eq=False, slots=True)
class Form:
    """What a region runs for its graph. ``call`` takes the graph's inputs
    and then its constants; with ``bound`` (a torch.vm._bound.Binding) the
    constants are taken once and ``bound.call`` takes the inputs. ``handed``:
    where the region hands the results out (results.places), None where the
    program's own operators made them. ``below_autocast``: it runs with the
    autocast keys of the trace off. ``unread``: the inputs it is handed
    detached (nothing of its graph takes them). ``repeatable``: a run that
    raises is a miss, and the code as written runs (``_run_graph``)."""

    call: Any
    bound: Any
    handed: list[Any] | None
    below_autocast: bool
    unread: list[int]
    repeatable: bool
    label: str


@dataclasses.dataclass(eq=False, slots=True)
class _Spec:
    """A tensor of an entry that a replay is handed over a copy: which
    copied storage it is in, and what a tensor over the copy needs."""

    group: int
    dtype: torch.dtype
    device: torch.device
    offset: int
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    requires_grad: bool


@dataclasses.dataclass(eq=False, slots=True)
class Entry:
    """See the module. ``inputs``: by place, the program's own object, or
    None where ``specs`` has the place. ``specs``: by place among the inputs
    and then the constants. ``keys``, ``versions``: (place, key) of the
    inputs and (place, version counter or None) of the inputs and constants
    that are read where they are. ``snaps``: the copies, one per storage.
    ``shared``: the copied storages that hold a constant. ``sums``: (place,
    ``storage_sum``) of the inputs that are read where they are. ``ran``:
    the run behind the entry returned."""

    bench: "Bench"
    inputs: list[Any]
    specs: dict[int, _Spec]
    keys: list[tuple[int, Any]]
    versions: list[tuple[int, int | None]]
    snaps: list[torch.Tensor]
    shared: frozenset[int] = frozenset()
    sums: list[tuple[int, torch.Tensor]] = dataclasses.field(default_factory=list)
    ran: bool = False

    def name(self, place: int) -> str:
        n = self.bench.n_inputs
        return f"input {place}" if place < n else f"constant {place - n}"

    def stale(self) -> str | None:
        """Why a replay of the entry would not run on what the program had
        at the entry, or None."""
        consts = self.bench.consts
        n = self.bench.n_inputs
        for place, key in self.keys:
            if key is None or not key.holds(self.inputs[place]):
                return f"{self.name(place)} is no longer the tensor it was (its sizes, dtype, device or requires_grad)"
        for place, version in self.versions:
            t = self.inputs[place] if place < n else consts[place - n]
            if version is None or t.is_inference():
                # Told by the sum of its bytes, where sums are taken.
                if not SUMS:
                    return f"{self.name(place)} counts no versions (an inference tensor), so whether it was written since cannot be told"
            elif t._version != version:
                return f"{self.name(place)} was written since"
        for place, was in self.sums:
            if not torch.equal(storage_sum(self.inputs[place]), was):
                return f"{self.name(place)} was written since (its bytes are not what they were, and no version counter moved)"
        for place, spec in self.specs.items():
            if spec.group in self.shared:
                t = self.inputs[place] if place < n else consts[place - n]
                if t.untyped_storage().nbytes() != self.snaps[spec.group].numel():
                    return f"the storage of {self.name(place)} is not as long as it was"
        return None

    def dry(self, scratch: list[torch.Tensor]) -> tuple[list[Any], list[Any]]:
        """The inputs and the constants a replay is handed: over
        ``scratch`` (one tensor of bytes per copied storage, at least as
        long as the copy) where the entry has a copy, else the program's.
        New tensors on every call: a run may leave one with other sizes."""
        n = self.bench.n_inputs
        inputs = list(self.inputs)
        consts = list(self.bench.consts)
        with torch.no_grad():
            for place, spec in self.specs.items():
                over = torch.empty(0, dtype=spec.dtype, device=spec.device).set_(
                    scratch[spec.group].untyped_storage(),
                    spec.offset,
                    spec.sizes,
                    spec.strides,
                )
                if spec.requires_grad:
                    over.requires_grad_(True)
                if place < n:
                    inputs[place] = over
                else:
                    consts[place - n] = over
        return inputs, consts

    def fill(self, scratch: list[torch.Tensor], but: frozenset[int]) -> None:
        """Before a run: the copied storages as they were at the entry,
        but for those of ``but``."""
        with torch.no_grad():
            for j, snap in enumerate(self.snaps):
                if j not in but:
                    scratch[j][: snap.numel()].copy_(snap)


class Keeping:
    """The entries one trial asked for: at most ``limit``, of the regions
    whose ``Bench.keeping`` refers to it. ``copy``: every input is copied at
    the entry. ``refused``: why no entry can be kept, once that is known.
    ``ns``: the time the entries took, on the program's calls."""

    def __init__(self, limit: int, copy: bool) -> None:
        self.limit = limit
        self.copy = copy
        self.entries: list[Entry] = []
        self.refused: str | None = None
        self.ns = 0

    def take(self, bench: "Bench", inputs: list[Any]) -> Entry | None:
        began = time.perf_counter_ns()
        try:
            entry = _entry(bench, inputs, self.copy)
        except Refused as e:
            self.refused = str(e)
            return None
        except Exception as e:
            # Nothing of a trial is raised into the program's call.
            self.refused = f"an entry could not be kept ({type(e).__name__}: {e})"
            return None
        self.entries.append(entry)
        self.ns += time.perf_counter_ns() - began
        return entry

    def held(self) -> dict[str, int]:
        """The bytes of the entries' copies, by device."""
        out: dict[str, int] = {}
        for entry in self.entries:
            for snap in entry.snaps:
                where = str(snap.device)
                out[where] = out.get(where, 0) + snap.numel()
        return out


def whole(t: torch.Tensor) -> torch.Tensor:
    """The bytes of the storage ``t`` is in, as a tensor over them: a
    tensor of its own, so a write through it moves no version counter of
    the program's."""
    storage = t.untyped_storage()
    flat = torch.empty(0, dtype=torch.uint8, device=t.device)
    return flat.set_(storage, 0, (storage.nbytes(),), (1,))


# ``storage_sum``: below this many eight-byte words a digest is the words
# themselves; above it they are summed in a table of this many columns.
_SUM_AS_IS = 4096
_SUM_COLUMNS = 64


def storage_sum(t: torch.Tensor) -> torch.Tensor:
    """A digest of the bytes of the storage ``t`` is in THAT DEPENDS ON
    WHERE EACH BYTE IS: a tensor of integers on ``t``'s device (nothing
    waits for it), compared with ``torch.equal``. The bytes are taken eight
    at a time as integers and laid out as a table of ``_SUM_COLUMNS``
    columns. The digest is the sum of every column (sums that wrap), the
    words behind the last full row as they are, and the digest, made the
    same way, of the sums of the rows; fewer than ``_SUM_AS_IS`` words are
    their own digest; the bytes behind the last word are kept as they are.
    Two passes over the memory and no copy of it; a few hundred words for
    a storage of any size.

    What it finds: EVERY WRITE THAT CHANGES ONE WORD OR TWO, so every two
    elements of 1, 2, 4 or 8 bytes that change places. (Two changed words
    in two columns move two column sums; in one column they are in two
    rows, and the sums of those rows are two changed words of the next
    table.) What it does not find: a write of four or more words that
    keeps every one of those sums (equal and opposite changes at the four
    corners of a rectangle of the table), and of two 16-byte elements
    (complex128) that change places only those a multiple of
    ``_SUM_COLUMNS`` words apart whose halves differ by opposite amounts."""
    with torch.no_grad():
        flat = whole(t)
        eights = flat.numel() // 8 * 8
        words = flat[:eights].view(torch.int64)
        parts = [flat[eights:].to(torch.int64)]
        while words.numel() >= _SUM_AS_IS:
            full = words.numel() // _SUM_COLUMNS * _SUM_COLUMNS
            table = words[:full].view(-1, _SUM_COLUMNS)
            parts += [table.sum(0), words[full:]]
            words = table.sum(1)
        return torch.cat([*parts, words])


def _entry(bench: "Bench", inputs: list[Any], copy: bool) -> Entry:
    from . import _rust

    n = bench.n_inputs
    every = [*inputs, *bench.consts]
    written = bench.writes(every)
    storage = [
        t.untyped_storage()._cdata if isinstance(t, torch.Tensor) else None
        for t in every
    ]
    groups: dict[int, int] = {}
    for place, s in enumerate(storage):
        if s is not None and (place in written or (copy and place < n)):
            groups.setdefault(s, len(groups))
    key_of = _rust().TensorKey.of
    shared = frozenset(groups[s] for s in storage[n:] if s is not None and s in groups)
    specs: dict[int, _Spec] = {}
    keys: list[tuple[int, Any]] = []
    versions: list[tuple[int, int | None]] = []
    sums: list[tuple[int, torch.Tensor]] = []
    summed: set[int] = set()
    first: dict[int, torch.Tensor] = {}
    for place, t in enumerate(every):
        if storage[place] is None:
            continue
        j = groups.get(storage[place])
        if j is None:
            versions.append((place, None if t.is_inference() else t._version))
            if place < n:
                keys.append((place, key_of(t)))
                if SUMS and storage[place] not in summed:
                    summed.add(storage[place])
                    sums.append((place, storage_sum(t)))
            continue
        if place < n and j in shared:
            # Replayed in place by a bound form, as the object it is.
            keys.append((place, key_of(t)))
        if t.requires_grad and not t.is_leaf:
            which = f"input {place}" if place < n else f"constant {place - n}"
            what = (
                "the region writes in place to"
                if storage[place] in {storage[p] for p in written}
                else "copy=True would copy"
            )
            raise Refused(
                f"{what} a tensor that carries autograd history ({which}): a copy of it would not be that tensor"
            )
        first.setdefault(j, t)
        specs[place] = _Spec(
            j,
            t.dtype,
            t.device,
            t.storage_offset(),
            tuple(t.shape),
            tuple(t.stride()),
            t.requires_grad,
        )
    with torch.no_grad():
        snaps = [whole(first[j]).clone() for j in range(len(groups))]
    held = [
        None if place in specs and specs[place].group not in shared else x
        for place, x in enumerate(inputs)
    ]
    return Entry(bench, held, specs, keys, versions, snaps, shared, sums)


@dataclasses.dataclass(eq=False, slots=True, weakref_slot=True)
class Bench:
    """See the module. Beside ``form`` and ``keeping``, what a trial needs
    of the region's trace, as references to what the close of the trace had
    in its hands (nothing is computed for it there):

    ``pipeline``: the block passes of the trace's own function. ``consts``:
    the tensors the graph reads that are no inputs. ``n_inputs``: the
    graph's inputs, the first ``n_tensors`` of them tensors, the others
    floats. ``input_types``: as the block passes were handed them.
    ``log``, ``log_unread``: the graph of the trace's operator log with the
    constants as its last inputs, and its inputs no record takes; None: the
    region runs a rebuilt graph. ``built``: the log as build.py read it (no
    record of it holds a tensor). ``gm``: the graph the function's own
    block passes were handed, where the close made one. ``lowered``: the
    trace was closed under a list with block passes, so that its entry is
    for what a lowering needs, and ``places`` / ``unlowered`` say where its
    results were, or why no pass is handed its graph. ``overlap``: how the
    trace's tensors stood in memory (exec/overlap.rs). ``word``,
    ``autocast``: the state of the thread the region is entered under, and
    the autocast keys that were on. ``repeatable``: the trace left nothing
    behind. ``wrote``: a row of the rule table said its run writes an
    operand or draws. ``grads``: a result of the traced run required grad.
    ``checked``: every constant is checked with the reads (``reads``), so a
    lowering may be bound to them. ``written``: see ``writes``. ``kept``:
    the trials whose candidate was put in, each with the form before.
    ``remembered``: by a candidate's key (torch/vm/_trial.py ``_blocks``)
    what it was lowered to here, the newest ``REMEMBERED``. ``outputs``:
    what a block pass made of a graph it was handed in a trial of this
    region (torch/vm/_pipeline.py ``Pipeline.outputs``)."""

    name: str
    pipeline: Any
    form: Form
    consts: list[torch.Tensor]
    n_inputs: int
    n_tensors: int
    input_types: list[Any]
    log: torch.fx.GraphModule | None
    log_unread: list[int]
    built: Any
    gm: torch.fx.GraphModule | None
    lowered: bool
    places: list[Any] | None
    unlowered: str | None
    overlap: Any
    word: Any
    autocast: Any
    repeatable: bool
    wrote: bool
    grads: bool
    reads: Any
    checked: bool
    keeping: Any = None
    written: frozenset[int] | None = None
    kept: list[tuple[Any, Form]] = dataclasses.field(default_factory=list)
    remembered: dict[Any, Any] = dataclasses.field(default_factory=dict)
    outputs: dict[Any, Any] = dataclasses.field(default_factory=dict)
    # Whether the reads tell ``rebind`` when a constant's data moved.
    told: bool = False

    def refusal(self) -> str | None:
        """Why no run of the region can be made a second time without the
        program seeing it, as far as its trace says: None if none."""
        # (An operator that is tagged as drawing and is told not to, a
        # dropout of a module in eval mode, draws nothing: the rule of the
        # checks that run operators again, torch/vm/_graph.py.)
        from torch.vm._graph import _draws

        built = self.built
        if self.log is None or built is None:
            return "the region keeps no operator log to run (torch._rust._set_cfg_region_log(False))"
        calls = [n for n in self.log.graph.nodes if n.op == "call_function"]
        drawing = next((n for n in calls if _draws(n)), None)
        if drawing is not None:
            return f"the region draws numbers ({drawing.target._schema.name}, call {calls.index(drawing)} of its log): running it again would draw them again"
        if built.calls:
            name = next(iter(built.calls)).target
            return f"the region holds a call that a pass merged into it to be made as it is ({name!r}): running it again would make the call again"
        if self.grads:
            return "the results of the region carry gradients (one required grad in its traced run), and a trial compares values: try the candidate where the function is called under torch.no_grad() (the region traced there is tried on its values), and compare the gradients of a build that has it in its list"
        if not calls:
            return "the region runs no operator"
        return None

    def writes(self, tensors: list[Any]) -> frozenset[int]:
        """The places, among the graph's inputs and then its constants,
        whose memory a run of the recorded operators may write: what a
        record of the log wrote, by the storages the traced run had, and
        what the schemas of the log's graph say (``inputs_written``, with
        ``tensors`` a call's own). Found once, at the first entry kept."""
        if self.written is None:
            from . import inputs_written

            built = self.built
            places = set(inputs_written(self.log, tensors))
            for k, facts in enumerate(built.inputs):
                if facts is not None and facts["storage"] in built.written:
                    places.add(k)
            for j, facts in enumerate(built.const_facts):
                if facts["storage"] in built.written:
                    places.add(self.n_inputs + j)
            if self.wrote and not places and not built.writes:
                # (A record that writes a tensor the graph made is where
                # the rule's write went: ``y.add_(1)`` of a product.)
                raise Refused(
                    "a rule of the engine says the region's run writes an operand or draws, and no record of its log shows where: nothing can be copied of memory that nothing names"
                )
            self.written = frozenset(places)
        return self.written

    def keep(self, inputs: list[Any]) -> Entry | None:
        """For the region's function, in front of a run: the entry of this
        call, if the trial that asked still takes one."""
        # (Read once: a trial that is dropped on another thread sets it None.)
        asked = self.keeping
        keeping = asked() if asked is not None else None
        if (
            keeping is None
            or keeping.refused is not None
            or len(keeping.entries) >= keeping.limit
        ):
            self.keeping = None
            return None
        return keeping.take(self, inputs)

    def rebind(self) -> None:
        """For exec/reads.rs, where a constant's data moved: the form in
        use is bound anew, if it is bound."""
        bound = self.form.bound
        if bound is not None:
            bound.rebind()

    def put(self, form: Form) -> None:
        """``form`` is what the region runs from its next entry on."""
        if form.bound is not None and not self.told:
            self.reads.bound(self.rebind)
            self.told = True
        self.form = form


def reference(bench: Bench) -> Form:
    """The region's recorded operators, as a form."""
    if bench.log is None:
        raise Refused(
            "the region keeps no operator log to run (torch._rust._set_cfg_region_log(False))"
        )
    return Form(
        bench.log.forward,
        None,
        None,
        False,
        bench.log_unread,
        False,
        "the recorded operators",
    )


def run(form: Form, inputs: list[Any], consts: list[Any], autocast: Any) -> Any:
    """One run of ``form`` as the region's function makes it, without the
    region's counters: ``inputs`` as ``handed`` gave them."""
    bound = form.bound
    call, rest = (form.call, consts) if bound is None else (bound.call, ())
    lent = _results.lent
    turn = lent.depth if form.handed is not None else None
    try:
        if turn is not None:
            lent.depth = turn + 1
        if form.below_autocast:
            with torch._C._ExcludeDispatchKeyGuard(autocast):
                out = call(*inputs, *rest)
        else:
            out = call(*inputs, *rest)
        if form.handed is None:
            return out
        return _results.hand_out(out, (*inputs, *consts), form.handed)
    finally:
        if turn is not None:
            lent.depth = turn


def handed(form: Form, inputs: list[Any]) -> list[Any]:
    """``inputs`` as a form is handed them (see ``Form.unread``)."""
    out = list(inputs)
    for i in form.unread:
        out[i] = out[i].detach()
    return out


def pass_graph(bench: Bench) -> torch.fx.GraphModule:
    """The region's traced graph as block passes are handed it, with the
    constants as its last inputs: a copy of the graph the close made for
    the function's own block passes, or, where the close made none (a list
    that runs every region on its log), the graph ``build.normalize``
    rebuilds from the log now, trimmed as the close trims it. The thread
    must be under the region's word."""
    from torch.vm._pipeline import _copy

    from . import _lift_constants, _Refused, _SKIP_OPS, build, logtrace

    if bench.gm is not None:
        return _copy(bench.gm)
    how = "the graph rebuilt from the region's operator log for the passes"
    if bench.built.pinned:
        raise Refused(
            f"{how} copies what aten::pin_memory handed back as it was (a tensor that is pinned already): no trial of this region"
        )
    try:
        gm = build.normalize(bench.built)
    except Exception as e:
        said = (str(e).splitlines() or [""])[0][:200]
        raise Refused(
            f"{how} could not be made ({type(e).__name__}: {said}): no trial of this region"
        ) from None
    if bench.built.lost:
        raise Refused(
            f"{how} does not show a float where the log has it, which the region's entry hands over as a number: no trial of this region"
        )
    logtrace._trim(gm, True)
    if any(n.target in _SKIP_OPS for n in gm.graph.nodes if n.op == "call_function"):
        raise Refused(f"{how} reads a tensor's value")
    try:
        consts = _lift_constants(gm)
    except _Refused as e:
        raise Refused(f"{how}: {e}") from None
    if list(map(id, consts)) != list(map(id, bench.consts)):
        raise Refused(f"{how} has other constants than the log's")
    return gm


def needs(bench: Bench, gm: torch.fx.GraphModule, inputs: list[Any]) -> None:
    """Raises ``Refused`` unless the region's entry, made for a region that
    runs its own operators, is also the entry of what takes the execution
    of ``gm`` over: what ``_region_of_graph`` asks of a trace closed under a
    list that lowers."""
    from . import _meta, _Refused, _rust

    tensors = inputs[: bench.n_tensors]
    why = "the candidate takes the region's execution over, and the region's entry was made for its own operators"
    try:
        keys = [_meta(t, "a tensor") for t in (*bench.consts, *tensors)]
    except _Refused as e:
        raise Refused(f"{why}: {e}") from None
    if any(key.marked for key in keys):
        raise Refused(
            f"{why}: a tensor with the conjugate or the negative bit under a lowering"
        )
    named = _stays.names(gm)
    if named is not None:
        raise Refused(
            f"{why}: {named}, and what a lowering makes has its tensors' own elements"
        )
    fixed = _rust().Overlap(tensors, bench.consts, True)
    if fixed.unplaced is not None:
        raise Refused(f"{why}: {fixed.unplaced}")
    if fixed.two_storages:
        raise Refused(f"{why}: two of its tensors overlap in two storages")
    if _stays.writes(gm):
        loose = _rust().Overlap(tensors, bench.consts, False)
        if fixed.key() != loose.key():
            raise Refused(
                f"{why}: tensors of its entries overlap and its graph writes to one, and what a lowering makes of that is for where each starts in its storage, which this entry does not check: try it on a function whose own list lowers (its regions' entries check that)"
            )
    # What the rebuilt graph's operators leave in an input's stand-in
    # (build.normalize): a graph that moves a key runs in no log's place
    # (logtrace.py ``rekeyed``).
    key_of = _rust().TensorKey.of
    left = bench.built.left if bench.gm is None else ()
    for k, (t, said) in enumerate(zip(tensors, left)):
        key = key_of(t)
        if said is not None and key is not None and key.moved(*said) != key:
            raise Refused(
                f"{why}: the graph rebuilt from its operator log changes the sizes, strides or requires_grad of input {k} in place, and only the log's own calls leave in a call's tensors what the run left"
            )


def lower(
    bench: Bench,
    pipe: Any,
    inputs: list[Any],
    places: list[Any] | None,
    unlowered: str | None,
    clock: dict[str, float],
) -> tuple[Form, Any, bool, torch.fx.GraphModule]:
    """What the block passes ``pipe`` (a torch.vm._pipeline.Pipeline made
    for a trial) make of the region's traced graph: the form, the report of
    the passes and whether the execution is taken over. ``inputs``: an
    entry's inputs as a replay is handed them, the traced run's for the
    passes. ``places``, ``unlowered``: where the results of the recorded
    operators are on that entry (results.places), or why no lowering hands
    them out; used for a region whose close did not ask. The constants the
    passes see are the region's own tensors: a pass may keep one. Also
    the graph the passes were handed (for ``needs`` of a later entry).
    ``clock``: the seconds of the graph and of the passes are added."""
    from torch.vm._bound import Binding

    from . import logtrace

    if bench.lowered:
        places, unlowered = bench.places, bench.unlowered
    began = time.perf_counter()
    gm = pass_graph(bench)
    made = time.perf_counter()
    clock["the graph for the passes"] = clock.get("the graph for the passes", 0.0) + (
        made - began
    )
    before = set(pipe.reports)
    examples = [*inputs, *bench.consts]
    # (Types of its own: the pipeline hears through a constant's type when
    # a pass reads the weight, and the region's are its function's.)
    types = [copy.copy(t) for t in bench.input_types]
    pipe.outputs = bench.outputs
    try:
        compiled, _, taken_over = pipe(
            bench.name, gm, examples, types, unlowered, bench.log
        )
    finally:
        pipe.outputs = None
    counts["lowered"] += 1
    clock["the passes"] = clock.get("the passes", 0.0) + time.perf_counter() - made
    (name,) = set(pipe.reports) - before
    report = pipe.reports[name]
    label = ", ".join(p for v in report.versions for p in v.passes) or "traced graph"
    if not taken_over and bench.log is not None:
        return (
            Form(
                compiled,
                None,
                None,
                False,
                bench.log_unread,
                pipe.as_traced and bench.repeatable,
                label,
            ),
            report,
            False,
            gm,
        )
    if taken_over and not bench.lowered:
        needs(bench, gm, inputs)
    bind = getattr(compiled, "bind", None)
    bound = Binding(bind, bench.consts) if bind is not None and bench.checked else None
    form = Form(
        compiled,
        bound,
        places if taken_over else None,
        bool(bench.autocast.raw_repr()),
        logtrace._unread(gm, inputs),
        False,
        label,
    )
    return form, report, taken_over, gm
