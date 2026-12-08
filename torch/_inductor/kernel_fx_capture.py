"""Non-invasive per-kernel minimal FX subgraph capture for TorchInductor.

Captures the minimal post-grad FX subgraph (from ``GraphLowering.orig_gm``) and
optional runtime boundary tensor snapshots for each compiled kernel in
``PythonWrapperCodegen``, with zero IR/lowering intrusion and zero overhead when off.
"""

from __future__ import annotations

import dataclasses
import logging
import operator
import os
import re
import threading
import uuid
from collections import defaultdict
from typing import Any, Callable, NamedTuple, TYPE_CHECKING

import torch
import torch.fx
from torch._inductor import config, ir
from torch._inductor.codegen.wrapper import WrapperLine
from torch._inductor.runtime.cache_dir_utils import cache_dir
from torch._inductor.virtualized import V


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from torch._inductor.codegen.common import IndentedBuffer
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen


log = logging.getLogger(__name__)
_REGISTRY_LOCK = threading.Lock()
_GRAPH_PLAN_REGISTRY: dict[str, KernelFxCapturePlan] = {}
_STEP_INVOCATION_COUNTER: dict[tuple[str, int], int] = defaultdict(int)
_STEP_CAPTURE_HOOK: Callable[[KernelFxCaptureRecord], None] | None = None


def is_kernel_fx_capture_enabled() -> bool:
    return bool(config.kernel_fx_capture.enabled)


def set_capture_hook(hook: Callable[[KernelFxCaptureRecord], None] | None) -> None:
    global _STEP_CAPTURE_HOOK
    _STEP_CAPTURE_HOOK = hook


def get_registered_plan(graph_key: str) -> KernelFxCapturePlan | None:
    with _REGISTRY_LOCK:
        return _GRAPH_PLAN_REGISTRY.get(graph_key)


def clear_registered_plans() -> None:
    with _REGISTRY_LOCK:
        _GRAPH_PLAN_REGISTRY.clear()
    _STEP_INVOCATION_COUNTER.clear()


def _iter_device_interfaces(values: Iterable[Any]) -> list[tuple[str, Any]]:
    devs = {
        v.device.type
        for v in values
        if isinstance(v, torch.Tensor) and v.device.type not in ("cpu", "meta")
    }
    if not devs:
        return []
    from torch._dynamo.device_interface import get_interface_for_device

    out: list[tuple[str, Any]] = []
    for d in devs:
        try:
            iface = get_interface_for_device(d)
            if iface is not None and (not hasattr(iface, "is_available") or iface.is_available()):
                out.append((d, iface))
        except Exception:
            pass
    return out


def _matches_kernel_filter(kernel_name: str) -> bool:
    pattern = config.kernel_fx_capture.kernel_filter
    if not pattern:
        return True
    try:
        return re.search(str(pattern), kernel_name) is not None
    except re.error:
        return str(pattern) in kernel_name


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "step"


def _to_cpu_snapshot(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().clone()
    return type(val)(_to_cpu_snapshot(v) for v in val) if isinstance(val, (tuple, list)) else val


def _tensor_meta(val: Any) -> dict[str, Any]:
    if isinstance(val, torch.Tensor):
        return {
            "shape": list(val.shape),
            "stride": list(val.stride()),
            "dtype": str(val.dtype),
            "device": str(val.device),
        }
    return {"type": type(val).__name__, "value": repr(val)}


class _MutationInfo(NamedTuple):
    arg_idx: int
    root_node: torch.fx.Node
    view_chain: tuple[torch.fx.Node, ...]


def _analyze_mutations(
    nodes: Sequence[torch.fx.Node],
) -> tuple[dict[torch.fx.Node, _MutationInfo], dict[torch.fx.Node, list[torch.fx.Node]]]:
    mutation_map: dict[torch.fx.Node, _MutationInfo] = {}
    root_mutations: dict[torch.fx.Node, list[torch.fx.Node]] = defaultdict(list)

    def _is_view(n: torch.fx.Node) -> bool:
        schema = getattr(n.target, "_schema", None) if (n.op == "call_function" and n.args) else None
        if not (schema and schema.arguments and schema.returns):
            return False
        a0, r0 = getattr(schema.arguments[0], "alias_info", None), getattr(schema.returns[0], "alias_info", None)
        return bool(a0 and r0 and (not a0.is_write) and (a0.before_set & r0.before_set))

    for node in nodes:
        schema = getattr(node.target, "_schema", None) if node.op == "call_function" else None
        if schema is None:
            continue
        arg_idx = next(
            (i for i, a in enumerate(schema.arguments) if getattr(a, "alias_info", None) and a.alias_info.is_write),
            None,
        )
        if arg_idx is None or arg_idx >= len(node.args) or not isinstance(node.args[arg_idx], torch.fx.Node):
            continue
        cur, chain, seen = node.args[arg_idx], [], set()
        while _is_view(cur) and cur not in seen and isinstance(cur.args[0], torch.fx.Node):
            seen.add(cur)
            chain.append(cur)
            cur = cur.args[0]
        mutation_map[node] = _MutationInfo(arg_idx, cur, tuple(reversed(chain)))
        root_mutations[cur].append(node)
    return mutation_map, dict(root_mutations)


@dataclasses.dataclass(frozen=True)
class CaptureTargetSpec:
    var_name: str
    buf_name: str
    fx_node_name: str
    is_mutation: bool = False
    mutation_root_name: str | None = None


@dataclasses.dataclass(frozen=True)
class KernelCaptureStepPlan:
    step_id: int
    kernel_name: str
    targets: tuple[CaptureTargetSpec, ...]


@dataclasses.dataclass
class KernelFxCaptureRecord:
    graph_key: str
    step_id: int
    kernel_name: str
    targets: list[tuple[str, str]]
    boundary_names: list[str]
    dump_dir: str | None = None
    repro_path: str | None = None
    data_path: str | None = None


class KernelFxCapturePlan:
    def __init__(
        self,
        graph_key: str,
        orig_gm: torch.fx.GraphModule,
        graph_input_names: Sequence[str],
        constants: dict[str, Any],
        steps: Sequence[KernelCaptureStepPlan],
        output_root_dir: str,
    ) -> None:
        self.graph_key, self.orig_gm, self.output_root_dir = graph_key, orig_gm, output_root_dir
        self.graph_input_names, self.constants, self.steps = tuple(graph_input_names), constants, tuple(steps)
        self.step_by_id = {s.step_id: s for s in self.steps}
        self.nodes = list(orig_gm.graph.nodes)
        self.node_by_name = {n.name: n for n in self.nodes}
        self.idx_of = {n: i for i, n in enumerate(self.nodes)}
        self.placeholder_nodes = [n for n in self.nodes if n.op == "placeholder"]
        self.mutation_map, self.root_mutations = _analyze_mutations(self.nodes)

    def fetch_attr(self, target: str) -> Any:
        if target in self.constants:
            return self.constants[target]
        obj: Any = self.orig_gm
        for part in target.split("."):
            obj = getattr(obj, part)
        return obj

    def slice_minimal_subgraph(
        self, targets: Sequence[torch.fx.Node], anchored_nodes: set[torch.fx.Node]
    ) -> tuple[list[torch.fx.Node], list[torch.fx.Node], torch.fx.GraphModule]:
        target_set, interior, boundaries, visited, stack = set(targets), set(), set(), set(), list(targets)
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            interior.add(cur)
            for dep in cur.all_input_nodes:
                if dep.op in ("placeholder", "get_attr") or (dep in anchored_nodes and dep not in target_set):
                    boundaries.add(dep)
                else:
                    stack.append(dep)
        ord_bounds = sorted(boundaries, key=self.idx_of.__getitem__)
        ord_interior = sorted(interior, key=self.idx_of.__getitem__)
        sub_graph = torch.fx.Graph()
        vmap = {b: sub_graph.placeholder(b.name) for b in ord_bounds}
        for n in ord_interior:
            vmap[n] = sub_graph.node_copy(n, vmap.__getitem__)
        sub_graph.output(tuple(vmap[t] for t in targets))
        sub_graph.lint()
        sub_gm = torch.fx.GraphModule(torch.nn.Module(), sub_graph)
        sub_gm.recompile()
        return ord_bounds, ord_interior, sub_gm


def _unwrap_direct_buffer(val: Any) -> ir.Buffer | None:
    if isinstance(val, ir.TensorBox):
        val = val.data
    if isinstance(val, ir.StorageBox):
        val = val.data
    return val if isinstance(val, ir.Buffer) else None


def _node_val_matches_buffer(node: torch.fx.Node, buf: ir.Buffer) -> bool:
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return False
    try:
        bsize, bdtype = buf.get_size(), buf.get_dtype()
    except Exception:
        return False
    return val.dtype == bdtype and len(val.shape) == len(bsize) and all(
        not (isinstance(a, int) and isinstance(b, int) and a != b) for a, b in zip(val.shape, bsize)
    )


def build_kernel_fx_buffer_map(graph: Any) -> dict[str, CaptureTargetSpec]:
    """Map live Inductor buffers to target post-grad FX nodes in three passes."""
    orig_gm = getattr(graph, "orig_gm", None)
    if orig_gm is None:
        return {}
    fx_env = getattr(graph, "_fx_capture_env", None) or {}
    removed = getattr(graph, "removed_buffers", set()) or set()
    orig_nodes = list(orig_gm.graph.nodes)
    idx_of, orig_set = {n: i for i, n in enumerate(orig_nodes)}, set(orig_nodes)
    skip_layouts = (ir.NoneLayout, ir.MultiOutputLayout, ir.MutationLayoutSHOULDREMOVE)
    buf_to_spec: dict[str, CaptureTargetSpec] = {}
    claimed: set[torch.fx.Node] = set()
    fx_to_direct_buf: dict[torch.fx.Node, str] = {}
    cands: dict[str, list[tuple[int, int, torch.fx.Node]]] = defaultdict(list)

    # Pass 1: Direct GraphLowering.run_node return values.
    for node in orig_nodes:
        if node.op not in ("call_function", "call_method", "call_module") or node not in fx_env:
            continue
        buf = _unwrap_direct_buffer(fx_env[node])
        if buf is None:
            continue
        bname = buf.get_name()
        fx_to_direct_buf[node] = bname
        if isinstance(buf, ir.InputBuffer) or bname in removed or isinstance(buf.get_output_spec(), skip_layouts):
            continue
        origins = getattr(buf, "origins", ()) or ()
        is_mo = (
            isinstance(buf, ir.MultiOutput) and node.op == "call_function" and node.target is operator.getitem
            and bool(node.args) and isinstance(node.args[0], torch.fx.Node)
            and (node.args[0] in origins or any(node.args[0] in getattr(i, "origins", ()) for i in getattr(buf, "inputs", ())))
        )
        prio = 3 if node in origins else (2 if is_mo else (1 if _node_val_matches_buffer(node, buf) else 0))
        if prio:
            cands[bname].append((prio, idx_of[node], node))

    for bname, items in cands.items():
        best = max(items, key=lambda x: (x[0], x[1]))[2]
        buf_to_spec[bname] = CaptureTargetSpec(bname, bname, best.name)
        claimed.add(best)

    # Pass 2 & 3: In-place mutations, then origins-sink fallback for templates/externs/views
    # (never stealing an FX node whose fx_env already points to another buffer).
    mutation_map, _ = _analyze_mutations(orig_nodes)
    for buf in getattr(graph, "buffers", ()):
        bname = buf.get_name()
        if bname in removed:
            continue
        mut_names = list(buf.get_mutation_names()) if hasattr(buf, "get_mutation_names") else []
        if mut_names:
            target_var = mut_names[0]
            origins = [o for o in (getattr(buf, "origins", ()) or ()) if o in orig_set]
            mut_origins = [o for o in origins if o in mutation_map]
            chosen = max(mut_origins, key=idx_of.__getitem__) if mut_origins else next(
                (o for o in sorted(origins, key=idx_of.__getitem__, reverse=True) if fx_to_direct_buf.get(o) == target_var),
                None,
            )
            if chosen is not None:
                minfo = mutation_map.get(chosen)
                buf_to_spec[bname] = CaptureTargetSpec(
                    target_var, bname, chosen.name, True, minfo.root_node.name if minfo else None
                )
                claimed.add(chosen)
            continue

        if bname in buf_to_spec or isinstance(buf, (ir.InputBuffer, ir.DonatedBuffer)) or isinstance(buf.get_output_spec(), skip_layouts):
            continue
        origins = [
            o for o in (getattr(buf, "origins", ()) or ())
            if o in orig_set and o.op in ("call_function", "call_method", "call_module") and o not in claimed
        ]
        origin_set = set(origins)
        sinks = [
            o for o in origins
            if not any(u in origin_set for u in o.users)
            and _node_val_matches_buffer(o, buf)
            and fx_to_direct_buf.get(o, bname) == bname
        ]
        if len(sinks) != 1:
            continue
        sink = sinks[0]
        if isinstance(buf, ir.ComputedBuffer) and not isinstance(buf, (ir.TemplateBuffer, ir.ExternKernel)):
            sval = fx_env.get(sink)
            sinner = sval.data if isinstance(sval, ir.TensorBox) else sval
            if sval is not None and not isinstance(sinner, ir.BaseView):
                continue
        buf_to_spec[bname] = CaptureTargetSpec(bname, bname, sink.name)
        claimed.add(sink)
    return buf_to_spec


class _KernelFxCaptureLine(WrapperLine):
    def __init__(self, wrapper: PythonWrapperCodegen, kind: str, **data: Any) -> None:
        self.wrapper, self.kind, self.data = wrapper, kind, data
        self.step_id: int | None = None
        self.resolved_targets: tuple[CaptureTargetSpec, ...] = ()

    def codegen(self, code: IndentedBuffer) -> None:
        if self.kind == "begin":
            items = ", ".join(f"{n!r}: {n}" for n in self.data["input_names"])
            code.writeline(f"_fx_capture_session = _fx_capture_begin({self.data['graph_key']!r}, {{{items}}})")
        elif self.kind == "capture" and self.step_id is not None and self.resolved_targets:
            items = ", ".join(f"{v!r}: {v}" for v in dict.fromkeys(t.var_name for t in self.resolved_targets))
            code.writeline(f"_fx_capture_session.capture_step({self.step_id}, {{{items}}})")
        elif self.kind == "end":
            code.writeline("_fx_capture_session.finish()")


class KernelFxCaptureWrapperTracker:
    """Per-wrapper compile-time helper; instantiated only when capture is enabled."""

    def __init__(self, wrapper: PythonWrapperCodegen) -> None:
        self.wrapper = wrapper
        self._pending_buffers: list[ir.Buffer] = []

    def is_active(self) -> bool:
        if not is_kernel_fx_capture_enabled():
            return False
        graph = getattr(V, "graph", None)
        if (
            graph is None or getattr(graph, "cpp_wrapper", False) or getattr(graph, "fx_wrapper", False)
            or getattr(graph, "is_const_graph", False) or getattr(graph, "orig_gm", None) is None
        ):
            return False
        from torch._inductor.codegen.wrapper import SubgraphPythonWrapperCodegen
        from torch._inductor.utils import is_codegen_graph_partition_subgraph

        return not isinstance(self.wrapper, SubgraphPythonWrapperCodegen) and not is_codegen_graph_partition_subgraph(self.wrapper)

    def record_pending(self, buf: Any) -> None:
        if self.is_active() and isinstance(buf, ir.Buffer) and not isinstance(buf, (ir.DonatedBuffer, ir.SubgraphBuffer, ir.InputBuffer)):
            if all(b.get_name() != buf.get_name() for b in self._pending_buffers):
                self._pending_buffers.append(buf)

    def emit_checkpoint(
        self, kernel_name: str, extra_buffers: Sequence[Any] = (), extra_defined_vars: Sequence[str] = ()
    ) -> None:
        if not self.is_active():
            return
        bufs = list(self._pending_buffers)
        self._pending_buffers.clear()
        seen = {b.get_name() for b in bufs}
        for eb in extra_buffers:
            if isinstance(eb, ir.Buffer) and not isinstance(eb, (ir.DonatedBuffer, ir.SubgraphBuffer, ir.InputBuffer)) and eb.get_name() not in seen:
                bufs.append(eb)
                seen.add(eb.get_name())
        if bufs:
            self.wrapper.writeline(
                _KernelFxCaptureLine(
                    self.wrapper, "capture", kernel_name=str(kernel_name),
                    candidate_buffers=bufs, extra_defined_vars=tuple(extra_defined_vars),
                )
            )

    def emit_node_checkpoint(
        self, node: Any, fallback_name: str, *, defines_var: bool = True,
        extra_buffers: Sequence[Any] = (), extra_defined_vars: Sequence[str] = (),
    ) -> None:
        if not self.is_active():
            return
        if isinstance(node, ir.Buffer):
            kname = getattr(node, "python_kernel_name", None) or (
                node.get_kernel_name() if hasattr(node, "get_kernel_name") else fallback_name
            )
            dvars = ((node.get_name(),) if defines_var else ()) + tuple(extra_defined_vars)
            self.emit_checkpoint(str(kname), (node, *extra_buffers), dvars)
        else:
            self.emit_checkpoint(fallback_name, extra_buffers, extra_defined_vars)

    def finalize_wrapper_lines(self) -> None:
        if not self.is_active():
            return
        from torch._inductor.codegen.wrapper import (
            AllocateLine, ExternKernelAllocLine, ExternKernelMultiOutLine, ExternKernelOutLine,
            FreeIfNotReusedLine, FreeLine, MultiOutputLine, ReinterpretLine, ReuseLine,
        )

        graph = V.graph
        buf_to_spec = build_kernel_fx_buffer_map(graph)
        if not buf_to_spec:
            return
        input_names = tuple(self.wrapper.get_graph_input_names())
        live_vars = set(input_names) | set(getattr(graph, "constants", {}).keys())
        steps: list[KernelCaptureStepPlan] = []
        for line in self.wrapper.lines:
            if isinstance(line, (AllocateLine, ExternKernelAllocLine, ExternKernelOutLine)):
                live_vars.add(line.node.get_name())
            elif isinstance(line, ExternKernelMultiOutLine):
                live_vars.update(o.get_name() for o in getattr(line.node, "out_variant_output_nodes", ()))
            elif isinstance(line, ReuseLine):
                if line.delete_old:
                    live_vars.discard(line.node.get_name())
                live_vars.add(line.reused_as.get_name())
            elif isinstance(line, ReinterpretLine):
                live_vars.add(line.reused_as.get_name())
            elif isinstance(line, MultiOutputLine):
                live_vars.add(line.result_name)
            elif isinstance(line, FreeLine) or (isinstance(line, FreeIfNotReusedLine) and not line.is_reused):
                live_vars.discard(line.node.get_name())
            elif isinstance(line, _KernelFxCaptureLine) and line.kind == "capture":
                live_vars.update(line.data["extra_defined_vars"])
                resolved, seen = [], set()
                for buf in line.data["candidate_buffers"]:
                    bname = buf.get_name()
                    spec = None if bname in graph.removed_buffers else buf_to_spec.get(bname)
                    if spec is not None and spec.var_name in live_vars and (spec.var_name, spec.fx_node_name) not in seen:
                        seen.add((spec.var_name, spec.fx_node_name))
                        resolved.append(spec)
                if resolved:
                    line.step_id, line.resolved_targets = len(steps), tuple(resolved)
                    steps.append(KernelCaptureStepPlan(line.step_id, line.data["kernel_name"], line.resolved_targets))
        if not steps:
            return
        graph_key = f"fx_capture_{getattr(graph, 'graph_id', 0)}_{uuid.uuid4().hex[:12]}"
        output_root = str(config.kernel_fx_capture.output_dir or os.path.join(cache_dir(), "kernel_fx_capture"))
        constants = {k: _to_cpu_snapshot(v) for k, v in getattr(graph, "constants", {}).items()}
        plan = KernelFxCapturePlan(graph_key, graph.orig_gm, input_names, constants, steps, output_root)
        with _REGISTRY_LOCK:
            if len(_GRAPH_PLAN_REGISTRY) >= 2048:
                _GRAPH_PLAN_REGISTRY.pop(next(iter(_GRAPH_PLAN_REGISTRY)), None)
            _GRAPH_PLAN_REGISTRY[graph_key] = plan
        imp = "from torch._inductor.kernel_fx_capture import fx_capture_begin as _fx_capture_begin"
        if not self.wrapper.imports.contains(imp):
            self.wrapper.imports.writeline(imp)
        self.wrapper.lines.insert(0, _KernelFxCaptureLine(self.wrapper, "begin", graph_key=graph_key, input_names=input_names))
        self.wrapper.lines.append(_KernelFxCaptureLine(self.wrapper, "end"))


def maybe_create_fx_capture_tracker(wrapper: PythonWrapperCodegen) -> KernelFxCaptureWrapperTracker | None:
    return KernelFxCaptureWrapperTracker(wrapper) if is_kernel_fx_capture_enabled() else None


class KernelFxCaptureSession:
    """Tracks live CPU boundary snapshots and slices minimal FX subgraphs per kernel step."""

    def __init__(self, plan: KernelFxCapturePlan, inputs: dict[str, Any]) -> None:
        self.plan = plan
        self.save_tensors = bool(config.kernel_fx_capture.save_tensors)
        self._captured_values: dict[torch.fx.Node, Any] = {}
        self._captured_meta: dict[torch.fx.Node, dict[str, Any]] = {}
        self._root_versions: dict[torch.fx.Node, dict[int, Any]] = defaultdict(dict)
        self._anchored_nodes: set[torch.fx.Node] = set()
        self.records: list[KernelFxCaptureRecord] = []
        for pnode in plan.placeholder_nodes:
            if pnode.name in inputs:
                raw = inputs[pnode.name]
                self._anchored_nodes.add(pnode)
                self._captured_meta[pnode] = _tensor_meta(raw)
                if self.save_tensors:
                    snap = _to_cpu_snapshot(raw)
                    self._captured_values[pnode] = snap
                    if pnode in plan.root_mutations:
                        self._root_versions[pnode][plan.idx_of[pnode]] = snap

    def _get_boundary_snapshot(self, dep: torch.fx.Node, reader_idx: int) -> Any:
        if dep.op == "get_attr":
            return _to_cpu_snapshot(self.plan.fetch_attr(str(dep.target)))
        if dep in self.plan.root_mutations and dep in self._root_versions:
            prior = [i for i in self._root_versions[dep] if i < reader_idx]
            if prior:
                return self._root_versions[dep][max(prior)]
        return self._captured_values.get(dep)

    def capture_step(self, step_id: int, actual_values: dict[str, Any]) -> None:
        step = self.plan.step_by_id.get(step_id)
        if step is None:
            return
        if self.save_tensors:
            for _, iface in _iter_device_interfaces(actual_values.values()):
                if hasattr(iface, "synchronize"):
                    iface.synchronize()
        present = [(t, actual_values[t.var_name]) for t in step.targets if t.var_name in actual_values]
        if not present:
            return
        inv_key = (self.plan.graph_key, step_id)
        _STEP_INVOCATION_COUNTER[inv_key] += 1
        targets = [self.plan.node_by_name[t.fx_node_name] for t, _ in present]
        ord_bounds, _, sub_gm = self.plan.slice_minimal_subgraph(targets, self._anchored_nodes)
        dump_dir = repro_path = data_path = None
        if _matches_kernel_filter(step.kernel_name):
            try:
                dump_dir, repro_path, data_path = _write_step_capture(
                    self, step, present, ord_bounds, sub_gm, _STEP_INVOCATION_COUNTER[inv_key]
                )
            except Exception as exc:
                log.warning("[KERNEL_FX_CAPTURE] step=%d kernel=%s: %r", step_id, step.kernel_name, exc)

        # Anchor outputs AFTER writing so in-place mutations record pre-mutation inputs above.
        for target, actual in present:
            fx_node = self.plan.node_by_name[target.fx_node_name]
            self._anchored_nodes.add(fx_node)
            self._captured_meta[fx_node] = _tensor_meta(actual)
            if self.save_tensors and (any(u.op != "output" for u in fx_node.users) or target.is_mutation):
                snap = _to_cpu_snapshot(actual)
                if target.is_mutation and fx_node in self.plan.mutation_map:
                    info = self.plan.mutation_map[fx_node]
                    self._root_versions[info.root_node][self.plan.idx_of[fx_node]] = snap
                    if not info.view_chain:
                        self._captured_values[fx_node] = snap
                else:
                    self._captured_values[fx_node] = snap

        rec = KernelFxCaptureRecord(
            self.plan.graph_key, step_id, step.kernel_name,
            [(t.buf_name, t.fx_node_name) for t, _ in present],
            [b.name for b in ord_bounds], dump_dir, repro_path, data_path,
        )
        self.records.append(rec)
        if _STEP_CAPTURE_HOOK is not None:
            _STEP_CAPTURE_HOOK(rec)

    def finish(self) -> None:
        self._captured_values.clear()
        self._root_versions.clear()


def fx_capture_begin(graph_key: str, inputs: dict[str, Any]) -> Any:
    for dev_type, iface in _iter_device_interfaces(inputs.values()):
        if hasattr(iface, "is_current_stream_capturing") and iface.is_current_stream_capturing():
            raise RuntimeError(f"config.kernel_fx_capture is incompatible with {dev_type} stream capture.")
    plan = get_registered_plan(graph_key)
    if plan is None:
        return type("_Noop", (), {"capture_step": lambda *a, **k: None, "finish": lambda *a: None})()
    return KernelFxCaptureSession(plan, inputs)


def _write_repro_script(
    dump_dir: str, step: KernelCaptureStepPlan, ord_bounds: Sequence[torch.fx.Node],
    sub_gm: torch.fx.GraphModule, boundary_meta: dict[str, dict[str, Any]], default_data_file: str,
) -> str:
    repro_path = os.path.join(dump_dir, "repro.py")
    if not os.path.exists(repro_path):
        indented = "\n".join(f"    {ln}" if ln else "" for ln in sub_gm.code.strip().splitlines())
        with open(repro_path, "w", encoding="utf-8") as f:
            f.write(
                f'"""Captured minimal FX subgraph: step {step.step_id} ({step.kernel_name})."""\n\n'
                "import os\nfrom math import inf, nan  # noqa: F401\nimport torch\n\n\n"
                f"class SubGraphModel(torch.nn.Module):\n{indented}\n\n\n"
                f"BOUNDARY_NAMES = {[b.name for b in ord_bounds]!r}\n"
                f"BOUNDARY_META = {boundary_meta!r}\nDEFAULT_DATA_FILE = {default_data_file!r}\n\n\n"
                "def run_repro(data_file=DEFAULT_DATA_FILE, device='cpu', compile_model=False):\n"
                "    p = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), data_file), "
                "map_location='cpu', weights_only=False)\n"
                "    ins = [p['inputs'][n].clone().to(device) if isinstance(p['inputs'][n], torch.Tensor) "
                "else p['inputs'][n] for n in BOUNDARY_NAMES]\n"
                "    m = torch.compile(SubGraphModel()) if compile_model else SubGraphModel()\n"
                "    outs = m(*ins)\n"
                "    return (outs if isinstance(outs, (tuple, list)) else (outs,)), p\n\n\n"
                'if __name__ == "__main__":\n'
                "    outs, p = run_repro()\n"
                "    print(f\"Replayed step {p['step_id']} ({p['kernel_name']}): {len(outs)} output(s)\")\n"
            )
    return repro_path


def _write_step_capture(
    session: KernelFxCaptureSession, step: KernelCaptureStepPlan,
    present: Sequence[tuple[CaptureTargetSpec, Any]], ord_bounds: Sequence[torch.fx.Node],
    sub_gm: torch.fx.GraphModule, invocation: int,
) -> tuple[str, str, str | None]:
    plan = session.plan
    min_idx = min(plan.idx_of[plan.node_by_name[t.fx_node_name]] for t, _ in present)
    dump_dir = os.path.join(plan.output_root_dir, plan.graph_key, f"step_{step.step_id:04d}_{_safe_name(step.kernel_name)}")
    os.makedirs(dump_dir, exist_ok=True)
    data_file = data_path = None
    if session.save_tensors:
        data_file = f"data_step_{invocation}.pth"
        data_path = os.path.join(dump_dir, data_file)
        torch.save(
            {
                "graph_key": plan.graph_key, "step_id": step.step_id, "kernel_name": step.kernel_name,
                "boundary_names": [b.name for b in ord_bounds],
                "target_specs": [dataclasses.asdict(t) for t, _ in present],
                "inputs": {b.name: session._get_boundary_snapshot(b, min_idx) for b in ord_bounds},
                "outputs": {t.buf_name: _to_cpu_snapshot(a) for t, a in present},
            },
            data_path,
        )
    bmeta = {b.name: session._captured_meta.get(b, {}) for b in ord_bounds}
    repro_path = _write_repro_script(dump_dir, step, ord_bounds, sub_gm, bmeta, data_file or "data_step_1.pth")
    return dump_dir, repro_path, data_path
