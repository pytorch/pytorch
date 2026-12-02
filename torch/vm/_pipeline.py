# mypy: allow-untyped-defs
"""Runs a function's block passes on each region the VM traces, and infers the
region's versions from the guards they add.

Versions: v0 is the origin (the block as the VM runs it without a region).
v1 is the traced graph. A pass that adds no guard that varies between calls
edits the top version; one that does stacks a new version on top, whose
fallback is what the passes before it made. Each call runs the highest
version whose guards hold.

Block passes before ``Autograd`` (or without it) see the block's forward
graph. With ``Autograd``, the top version is differentiated with AOT
Autograd: passes up to ``Partition`` see the joint graph, and those after it
see the forward and backward graphs (or the inference graph, for a block
that needs no gradients). Lower versions run their graphs as they are, and
autograd differentiates the ops they run.
"""

import dataclasses
import functools
import logging
import os
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.fx
from torch.vm import _guards
from torch.vm._bound import bind_versions, BoundLowering
from torch.vm._examples import Examples, raw
from torch.vm._graph import (
    _Again,
    below_autocast,
    copy_graph_module,
    data_reads,
    direct,
    Notes,
    run_of,
    specialize_floats,
)
from torch.vm._types import exact, TensorType, Type


log = logging.getLogger(__name__)

VERIFY = bool(os.environ.get("TORCH_VM_VERIFY"))
# How many outputs of passes a region remembers for its trials (``_apply``).
OUTPUTS = 16


@dataclasses.dataclass(frozen=True)
class VersionInfo:
    """One version of one region: v1 is the traced graph, higher numbers are
    more specialized and tried first (v0, the origin, runs when the region's
    own guard misses)."""

    region: str
    number: int
    passes: tuple[str, ...]
    guards: tuple[tuple[str, _guards.Check], ...]
    hits: int
    misses_by_guard: dict[str, int]


@dataclasses.dataclass
class Version:
    label: str
    passes: list[str]
    gm: torch.fx.GraphModule
    # Checked on every call: (input index, check).
    checks: list[tuple[int, _guards.Check]]
    run: Callable | None = None
    hits: int = 0
    # By the check that failed first.
    misses: dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Report:
    """What the passes did to one region, for ``vm.explain``."""

    name: str
    input_types: list[Type]
    versions: list[Version] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    # A pass read a weight's value: what the passes made is for these
    # weights only.
    const_read: bool = False
    # (pass, seconds) of every block pass that was called for the region.
    seconds: list[tuple[str, float]] = dataclasses.field(default_factory=list)
    # The runs a trial's candidate made in the region's place while it was
    # kept, once the trial is taken out (torch.vm.trial).
    trial_runs: int = 0

    def weight_read(self) -> None:
        self.const_read = True


def _name(p: Any) -> str:
    return getattr(p, "__name__", None) or repr(p)


def _copy(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    # Graph deepcopy copies node meta shallowly, so example values are shared.
    out = copy_graph_module(gm)
    out.meta.update(gm.meta)
    out.meta.pop("vm_propagated", None)
    out.meta["vm_replacements"] = list(gm.meta.get("vm_replacements", ()))
    return out


def _tolerance(gm: torch.fx.GraphModule) -> dict[str, float]:
    reps = gm.meta.get("vm_replacements", ())
    if not reps:
        return {}
    return {"atol": max(r[1] for r in reps), "rtol": max(r[2] for r in reps)}


def _target(ph: list[str], i: int) -> str:
    return ph[i] if 0 <= i < len(ph) else "<state>" if i == -1 else "?"


class Pipeline:
    """A function's block passes, split at ``Autograd`` and ``Partition``."""

    def __init__(
        self,
        block_passes: Sequence[Any],
        autograd: Any,
        partition: Any,
        positions: dict[int, int],
        verify: bool = False,
    ) -> None:
        # positions: index in block_passes -> how many of Autograd/Partition precede it.
        self.forward = [p for i, p in enumerate(block_passes) if positions[i] == 0]
        self.joint = [p for i, p in enumerate(block_passes) if positions[i] == 1]
        self.post = [p for i, p in enumerate(block_passes) if positions[i] == 2]
        self.autograd = autograd
        self.partition = partition
        # With no block pass a region runs its graph as it was traced.
        self.as_traced = not block_passes and autograd is None
        # Whether the forward passes are the whole list: what the last of
        # them returns is then what a region runs.
        self.forward_only = autograd is None and len(self.forward) == len(block_passes)
        self.reports: dict[str, Report] = {}
        self.verify = verify or VERIFY
        self.step_begins = [
            p.step_begin for p in block_passes if hasattr(p, "step_begin")
        ]
        # For a trial's candidate (torch/_rust_inductor/bench.py ``lower``
        # sets it for the one call): what each forward pass made of each
        # graph it was handed in an earlier trial of the region, used again
        # for the same pass and the same graph (``_output_key``). None:
        # every pass is called.
        self.outputs: dict[Any, Any] | None = None

    def lowers(self, gm: torch.fx.GraphModule) -> bool:
        """Whether block passes are given ``gm``: not on a list that runs a
        region's graph as traced, and not a graph that reads ``.data``, which
        only the graph as traced reads as what it is (data_reads)."""
        return not self.as_traced and not data_reads(gm)

    def __call__(
        self,
        name: str,
        gm: torch.fx.GraphModule,
        inputs: list[Any],
        input_types: list[Type],
        as_traced: str | None = None,
        logged: torch.fx.GraphModule | None = None,
    ) -> tuple[Callable, bool, bool]:
        """The region's function of its inputs, whether a pass read a
        weight's value (so it's only for these weights), and whether the
        execution is taken over: the function runs something else than the
        code torch.fx generates for ``gm``'s graph, the graph as the first
        pass is given it (_graph.run_of says it of what each version
        calls), in one of its versions at least. Where the results of such
        a function are is its own, and the region hands them out where the
        traced call had them (torch/_rust_inductor/results.py). That is
        so for a lowering and for a graph a pass rewrote, whatever its
        nodes are: nothing checks that a rewrite keeps where results are
        (``aten.alias`` in the place of ``aten.clone`` does not).
        A function that is not taken over runs the program's operators as
        the traced call ran them, and returns what they made: no block
        pass in the list, every pass dropped, ``as_traced``, or passes
        that left the graph as it was (they looked at it, marked its
        nodes, added guards). ``as_traced``: why no block pass is given
        this graph, if the tracer has a reason (the results of the traced
        call share memory, or one has a conjugate or negative bit).
        ``logged``: the graph of the operator log that ``gm`` was rebuilt
        from, with ``gm``'s inputs: the program's operators as the traced
        call called them, one call per record. Where the execution is not
        taken over, every version runs it in the place of ``gm``'s code
        (the versions keep their guards and their hits). A function that
        is taken over in one version runs what the passes made in all of
        them, ``gm`` as it was rebuilt included."""
        if name in self.reports:
            name = f"{name} #{sum(1 for k in self.reports if k.startswith(name))}"
        report = Report(name, input_types)
        self.reports[name] = report
        consts = [
            (i, t)
            for i, t in enumerate(input_types)
            if isinstance(t, TensorType) and t.is_const
        ]
        weights = frozenset(i for i, _ in consts)
        for _, const_type in consts:
            const_type._on_const = report.weight_read
        # The traced run's tensors, for the passes: every graph a pass is
        # given, and what it makes of it, refers to this one object. A pass
        # that takes a weight out of it has read the weight's value.
        examples = gm.meta["vm_example_inputs"] = Examples(
            list(inputs), weights, report.weight_read
        )
        gm.meta["vm_stage"] = "forward"
        gm.meta["vm_const_inputs"] = [
            p.name
            for p, t in zip(gm.graph.find_nodes(op="placeholder"), input_types)
            if isinstance(t, TensorType) and t.is_const
        ]
        versions = [Version("v1", [], gm, [])]
        if as_traced is None and not self.lowers(gm):
            as_traced = "the graph reads .data of a tensor, which only the graph as traced does (a lowering would count the tensor's versions)"
        traced_only = not self.as_traced and as_traced is not None
        if traced_only:
            report.notes.append(f"no block pass ran: {as_traced}")
        for i, p in enumerate(() if traced_only else self.forward):
            last = self.forward_only and i == len(self.forward) - 1
            out = self._apply(
                p, versions[-1].gm, input_types, inputs, report, last=last
            )
            if out is None:
                continue
            new, lifted = out
            if lifted.dynamic:
                versions.append(
                    Version(
                        f"v{len(versions) + 1}",
                        [_name(p)],
                        new,
                        versions[-1].checks + lifted.dynamic,
                    )
                )
            else:
                versions[-1].gm = new
                versions[-1].passes.append(_name(p))
        # The graphs live as long as the function. Kept with them, the tensors
        # of the one call that was traced would too: the batch, every gradient
        # an optimizer's region was handed.
        examples.clear()
        for v in versions:
            v.gm.meta.pop("vm_example_inputs", None)
        report.versions = versions
        top = versions[-1]
        if self.autograd is not None and not traced_only:
            if any(isinstance(x, float) for x in inputs):
                # AOT Autograd bakes floats in: its version holds for these values.
                special = specialize_floats(top.gm, inputs)
                lifted = _guards.lift(special, inputs)
                versions.append(
                    Version(
                        f"v{len(versions) + 1}",
                        ["Autograd (floats specialized)"],
                        special,
                        top.checks + lifted.dynamic,
                    )
                )
                top = versions[-1]
            top.run = self._autograd(top.gm, inputs, input_types, report)
        # AOT Autograd's function is no graph of this pipeline's.
        taken_over = top.run is not None
        for v in versions:
            if v.run is None:
                # By what runs: the code torch.fx made for the graph as
                # the first pass was given it. A graph a pass changed, and
                # a forward a pass set, are the pass's own.
                v.run, as_traced = run_of(v.gm, gm)
                taken_over = taken_over or not as_traced
        if self.verify:
            self._verify(versions, inputs, report, gm)
        if logged is not None and not taken_over:
            for v in versions:
                v.run = logged.forward
        return _dispatch(versions), report.const_read, taken_over

    def _apply(self, p, gm, input_types, inputs, report, stage="forward", last=False):
        """Runs pass p on a copy of gm: (its graph, its guards), or None if it
        raised, added a guard that never holds here, or made a graph with
        an operator that may write to an input ``gm`` does not write (its
        edits dropped). ``last``: no block pass of the list is given what p
        returns."""
        from torch.vm.passes import Inductor, InductorSegments

        work = _copy(gm)
        # For vm.passes.Inductor, and only where the pass is Inductor's own
        # call: whether nothing but the region's function calls what it
        # lowers to. A pass that wraps Inductor and hands it this graph is
        # not told so.
        own = (Inductor.__call__, InductorSegments.__call__)
        work.meta["vm_last_pass"] = last and type(p).__call__ in own
        # What the pass says about the region (vm.note): rows of explain,
        # whether its graph is taken or not.
        said = work.meta["vm_notes"] = Notes()
        key = made = None
        outputs = self.outputs if stage == "forward" else None
        if outputs is not None:
            key = _output_key(p, work, inputs)
            made = outputs.get(key)
        read = report.const_read
        try:
            if made is not None:
                from torch._rust_inductor import bench

                # The graph as the pass returned it then, with this call's
                # example inputs: the pass is not called.
                new = _copy(made[0])
                new.meta["vm_example_inputs"] = gm.meta["vm_example_inputs"]
                said.extend(made[1])
                said.append(
                    "what it made of this graph in an earlier trial is used again"
                )
                bench.counts["outputs"] += 1
            else:
                began = time.perf_counter()
                try:
                    new = p(work, input_types)
                finally:
                    report.seconds.append((_name(p), time.perf_counter() - began))
            if not isinstance(new, torch.fx.GraphModule):
                raise TypeError(
                    f"a block pass returns a GraphModule, not {type(new).__name__} (vm.lower_to wraps a callable)"
                )
            new.meta.pop("vm_notes", None)
            new.meta.pop("vm_last_pass", None)
            if outputs is not None and made is None and report.const_read == read:
                # (Not of a pass that read a weight's value: what it made
                # is for those values. The key holds what it names by
                # address.)
                outputs[key] = (_copy(new), list(said))
                while len(outputs) > OUTPUTS:
                    del outputs[next(iter(outputs))]
            lifted = _guards.lift(new, raw(gm))
        except Exception as e:
            report.notes.extend(f"{_name(p)} ({stage}): {text}" for text in said)
            report.notes.append(
                f"{_name(p)} ({stage}): raised {type(e).__name__}: {e}; dropped"
            )
            warnings.warn(
                f"torch.vm: block pass {_name(p)} raised on {report.name} ({stage}), so it's skipped there: {type(e).__name__}: {e}",
                stacklevel=2,
            )
            return None
        from torch._rust_inductor import inputs_written

        report.notes.extend(f"{_name(p)} ({stage}): {text}" for text in said)
        more = inputs_written(new, raw(gm)) - inputs_written(gm, raw(gm))
        if more:
            # The region hands out copies of such a graph's results: a
            # write to an input cannot be taken back that way.
            names = [n.name for n in new.graph.find_nodes(op="placeholder")]
            shown = ", ".join(names[i] for i in sorted(more))
            report.notes.append(
                f"{_name(p)} ({stage}): its graph has an operator that may write to {shown}, which the graph it was given does not write; dropped"
            )
            warnings.warn(
                f"torch.vm: block pass {_name(p)} made a graph on {report.name} ({stage}) that may write to {shown}, which the graph it was given does not write, so it's skipped there",
                stacklevel=2,
            )
            return None
        if lifted.failed:
            shown = ", ".join(f"{c!r} on {n}" for n, c in lifted.failed)
            report.notes.append(
                f"{_name(p)} ({stage}): {shown} doesn't hold for this region's inputs; dropped"
            )
            return None
        if lifted.held:
            shown = ", ".join(f"{c!r} on {n}" for n, c in lifted.held)
            report.notes.append(
                f"{_name(p)} ({stage}): {shown} holds for every input this region runs on; merged"
            )
        changes = [
            r[0]
            for r in new.meta.get("vm_replacements", ())[
                len(gm.meta.get("vm_replacements", ())) :
            ]
            if r[3] == "changes"
        ]
        uneven = [c for _, c in lifted.dynamic if not c.rank_uniform]
        if changes and uneven:
            shown = ", ".join(map(repr, uneven))
            report.notes.append(
                f"{_name(p)} ({stage}): it changes collectives, so its guards must agree on every rank, and {shown} may not; dropped"
            )
            return None
        if lifted.dynamic and stage != "forward":
            report.notes.append(
                f"{_name(p)} ({stage}): guards that vary between calls are only supported before Autograd; dropped"
            )
            return None
        return new, lifted

    def _stage(self, passes, stage, report, input_types):
        """A compiler for AOT Autograd running ``passes`` on one graph."""

        def compile(g, ins):
            # AOT Autograd hands the joint graph's inputs as (primals, tangents).
            nested = stage == "joint" and all(isinstance(x, (list, tuple)) for x in ins)
            flat = [x for part in ins for x in part] if nested else list(ins)
            types = [
                input_types[i]
                if stage != "backward" and i < len(input_types)
                else exact(x)
                for i, x in enumerate(flat)
            ]
            # Which inputs of a backward graph come from a weight is not
            # known: every tensor of it counts as one.
            weights = (
                None
                if stage == "backward"
                else frozenset(
                    i
                    for i, t in enumerate(types)
                    if isinstance(t, TensorType) and t.is_const
                )
            )
            examples = Examples(flat, weights, report.weight_read)
            g.meta.update(vm_example_inputs=examples, vm_stage=stage)
            for p in passes:
                out = self._apply(p, g, types, ins, report, stage)
                if out is not None:
                    g = out[0]
                    report.notes.append(f"{_name(p)} ran on the {stage} graph")
            # For the passes only, as the region's own (see __call__).
            examples.clear()
            g.meta.pop("vm_example_inputs", None)
            return direct(g) or g

        return compile

    def _autograd(self, gm, inputs, input_types, report):
        from torch._functorch.aot_autograd import aot_module_simplified
        from torch._inductor.decomposition import select_decomp_table
        from torch.vm.passes import Inductor

        def partition(joint, joint_inputs, **kwargs):
            joint = self._stage(self.joint, "joint", report, input_types)(
                joint, joint_inputs
            )
            if not isinstance(joint, torch.fx.GraphModule):
                raise TypeError(
                    "a pass between Autograd and Partition lowered the joint graph"
                )
            return self.partition.split(joint, joint_inputs, **kwargs)

        lowered_by_inductor = any(isinstance(p, Inductor) for p in self.post)
        return aot_module_simplified(
            below_autocast(gm),
            inputs,
            fw_compiler=self._stage(self.post, "forward_graph", report, input_types),
            bw_compiler=self._stage(self.post, "backward", report, input_types),
            inference_compiler=self._stage(self.post, "inference", report, input_types),
            partition_fn=partition,
            decompositions=select_decomp_table() if lowered_by_inductor else {},
            keep_inference_input_mutations=True,
        )

    def _verify(self, versions, inputs, report, traced):
        """Compares each version with the one below on the traced run's inputs
        and drops those that differ (within their replacements' tolerances).
        They run as a region runs them: with autocast off (see
        torch._rust_inductor._region_of_graph). The inputs are the
        program's tensors after the traced run, and a version is run whole:
        where the graph as traced has a node that cannot be run a second
        time (it writes to a tensor of the program, draws numbers, or is a
        call that a cfg pass merged into the region: _graph._Again),
        nothing is compared, and a note says so. One version alone has
        nothing to be compared with, and is not run."""
        from torch._rust_inductor import autocast_on

        again = _Again(traced, inputs)
        if again.left or again.same:
            first = next(
                n for n in traced.graph.nodes if n in again.left or n in again.same
            )
            why = again.left.get(first, "it writes to an input in place")
            report.notes.append(
                f"verify: the versions are not run a second time to be compared ({first.name}: {why})"
            )
            return
        if len(versions) < 2:
            return
        with torch.no_grad(), torch._C._ExcludeDispatchKeyGuard(autocast_on()):
            want = versions[0].run(*inputs)
            for v in versions[1:]:
                got = v.run(*inputs)
                try:
                    tolerance = _tolerance(v.gm)
                    torch.testing.assert_close(
                        list(got),
                        list(want),
                        rtol=tolerance.get("rtol"),
                        atol=tolerance.get("atol"),
                    )
                except AssertionError as e:
                    report.notes.append(
                        f"verify: {v.label} ({', '.join(v.passes)}) differs from the version below: {e}; dropped"
                    )
                    v.checks = [(-1, _Never())]
                    continue
                want = got


def _output_key(p: Any, gm: torch.fx.GraphModule, inputs: list[Any]) -> Any:
    """What a block pass's output is remembered by in the trials of one
    region: the pass (the object, or one equal to it where it compares by
    its parameters), the code of the graph it is handed and the objects
    that code names (the operators and callables of its nodes, by
    identity), the key of every example input (shape, strides, dtype,
    device, requires_grad; exec/tensor_key.rs), which inputs are constants,
    the tolerances recorded with replacements so far, whether the pass is
    the last, and the thread's grad mode and autocast keys. NOT in it: the
    code behind a callable the graph names. A pass is taken to be a
    function of what the key holds; one that reads a weight's value is not
    remembered (``Report.const_read``)."""
    from torch._rust_inductor import _named, _rust, autocast_on

    key_of = _rust().TensorKey.of
    named = _named(gm)
    try:
        hash(p)
        who = p
    except TypeError:
        who = id(p)
    return (
        who,
        gm.code,
        tuple(map(id, named)),
        tuple(key_of(x) if isinstance(x, torch.Tensor) else type(x) for x in inputs),
        tuple(gm.meta.get("vm_const_inputs", ())),
        tuple(r[1:] for r in gm.meta.get("vm_replacements", ())),
        gm.meta.get("vm_last_pass"),
        torch.is_grad_enabled(),
        autocast_on().raw_repr(),
        _Held((p, named)),
    )


class _Held:
    """Keeps alive what a key names by address; equal to every other."""

    def __init__(self, what: Any) -> None:
        self.what = what

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Held)

    def __hash__(self) -> int:
        return 0


class _Never(_guards.Check):
    dynamic = True

    def holds(self, t, value_of):
        return False


def _dispatch(versions: list[Version]) -> Callable:
    def runner(v: Version) -> Callable:
        if v.run is None:
            raise AssertionError(f"version {v.label} has nothing to run")
        return v.run

    base, run_base = versions[0], runner(versions[0])
    guarded = [(v, runner(v)) for v in reversed(versions[1:])]

    def run(*inputs):
        for v, run_version in guarded:
            failed = _guards.failing(v.checks, inputs)
            if failed is None:
                v.hits += 1
                return run_version(*inputs)
            key = repr(failed[1])
            v.misses[key] = v.misses.get(key, 0) + 1
        base.hits += 1
        return run_base(*inputs)

    # For a trial of the region (torch/vm/_trial.py), whose runs of this
    # function are none of the region's: it puts the counters back.
    run.versions = versions  # type: ignore[attr-defined]
    # For torch._rust_inductor._region_of_graph, which binds per region.
    calls = [run_base, *(call for _, call in guarded)]
    if any(isinstance(call, BoundLowering) for call in calls):
        bind = functools.partial(bind_versions, base, run_base, guarded)
        run.bind = bind  # type: ignore[attr-defined]
    return run


def _selected(reports: dict[str, Report], block: int | None) -> list[Report]:
    return [r for name, r in reports.items() if block is None or f":bb{block} " in name]


def versions(reports: dict[str, Report], block: int | None = None) -> list[VersionInfo]:
    out = []
    for r in _selected(reports, block):
        for k, v in enumerate(r.versions):
            ph = [p.name for p in v.gm.graph.find_nodes(op="placeholder")]
            guards = tuple((_target(ph, i), c) for i, c in v.checks)
            out.append(
                VersionInfo(
                    r.name, k + 1, tuple(v.passes), guards, v.hits, dict(v.misses)
                )
            )
    return out


def explain(
    reports: dict[str, Report], block: int | None = None, view: str = "cfg"
) -> str:
    lines = []
    for r in _selected(reports, block):
        lines.append(
            f"{r.name}: v0 = origin, plus {len(r.versions)} version(s); tried highest first"
        )
        lines.append(f"  input_types: [{', '.join(map(repr, r.input_types))}]")
        for v in reversed(r.versions):
            misses = f", misses {v.misses}" if v.misses else ""
            lines.append(
                f"  version {v.label}  [{', '.join(v.passes) or 'traced graph'}]  hits {v.hits}{misses}"
            )
            ph = [p.name for p in v.gm.graph.find_nodes(op="placeholder")]
            for i, c in v.checks:
                lines.append(f"    guard {c!r} on {_target(ph, i)}")
            if view == "fx":
                lines.extend(f"    {line}" for line in v.gm.code.strip().splitlines())
        if r.trial_runs:
            lines.append(
                f"  and {r.trial_runs} run(s) of a trial's candidate that was kept here and taken out"
            )
        lines.extend(f"  note: {n}" for n in r.notes)
    return "\n".join(lines)
