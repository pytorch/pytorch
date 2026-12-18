"""Opt-in CUDA graph rewrites for NCCL graph mixing."""

from __future__ import annotations

from graphlib import TopologicalSorter
from typing import Any

import torch
from torch.cuda._graph_annotations import (
    _get_graph_nodes,
    _get_node_type,
    remove_node_annotation,
)
from torch.cuda._utils import _check_cuda_bindings as _check, _ensure_cuda_version


__all__ = ["get_nccl_graph_events", "NCCLEventNodeGraphHooks"]


class _Graph:
    def __init__(self, raw: Any, events: set[int] | None = None) -> None:
        from cuda.bindings import driver, runtime

        # A child handle can be a view into temporary cudaGraphNodeParams.
        # Keep its value alive until apply() rewires the embedded graph.
        self.raw = int(raw)
        self.waits: dict[Any, int] = {}
        self.records: dict[Any, int] = {}
        self.children: dict[Any, _Graph] = {}
        self.conditions: dict[Any, list[_Graph]] = {}
        self.remove: set[Any] = set()
        self.wrap: dict[Any, set[int]] = {}
        types = driver.CUgraphNodeType
        nodes = _get_graph_nodes(raw)
        for node in nodes:
            kind = _get_node_type(node)
            if kind == types.CU_GRAPH_NODE_TYPE_WAIT_EVENT:
                event = int(_check(runtime.cudaGraphEventWaitNodeGetEvent(node)))
                if events is None or event in events:
                    self.waits[node] = event
            elif kind == types.CU_GRAPH_NODE_TYPE_EVENT_RECORD:
                event = int(_check(runtime.cudaGraphEventRecordNodeGetEvent(node)))
                if events is None or event in events:
                    self.records[node] = event
            elif kind == types.CU_GRAPH_NODE_TYPE_GRAPH:
                params = _check(runtime.cudaGraphNodeGetParams(node))
                self.children[node] = _Graph(params.graph.graph, events)
            elif kind == types.CU_GRAPH_NODE_TYPE_CONDITIONAL:
                params = _check(runtime.cudaGraphNodeGetParams(node))
                self.conditions[node] = [
                    _Graph(body, events) for body in params.conditional.phGraph_out
                ]

        self.pred: dict[Any, set[Any]] = {n: set() for n in nodes}
        self.succ: dict[Any, set[Any]] = {n: set() for n in nodes}
        self.ports: dict[tuple[Any, Any], int] = {}
        *_, count = _check(runtime.cudaGraphGetEdges(raw, 0))
        if count:
            src, dst, data, _ = _check(runtime.cudaGraphGetEdges(raw, count))
            for a, b, edge in zip(src, dst, data, strict=True):
                # Programmatic dependencies run between kernels and do not
                # order their completion. Leave them out of the reachability DAG.
                if edge.type:
                    continue
                self.pred[b].add(a)
                self.succ[a].add(b)
                if edge.from_port:
                    self.ports[a, b] = edge.from_port

    def plan_hoist(self, inside: bool = False) -> tuple[set[int], set[int]]:
        waits, records = set(self.waits.values()), set(self.records.values())
        if inside:
            self.remove.update(self.waits)
            self.remove.update(self.records)
        for child in self.children.values():
            w, r = child.plan_hoist(inside)
            waits.update(w)
            records.update(r)
        for node, bodies in self.conditions.items():
            for index, body in enumerate(bodies):
                w, r = body.plan_hoist(True)
                if w != r:
                    raise RuntimeError(
                        f"NCCL event wait and record must both be present in "
                        f"conditional body {index} (unpaired events: {w ^ r})"
                    )
                if inside:
                    waits.update(w)
                    records.update(r)
                elif w:
                    self.wrap.setdefault(node, set()).update(w)
        return waits, records

    def plan_prune(self, reverse: bool, incoming: set[int]) -> set[int]:
        # CUDA executes all dependencies. One ordered predecessor suffices,
        # including one in a child graph that executes unconditionally.
        for bodies in self.conditions.values():
            for body in bodies:
                body.plan_prune(reverse, set())
        edges = self.succ if reverse else self.pred
        targets = self.records if reverse else self.waits
        reached: dict[Any, set[int]] = {}
        result = incoming.copy()
        for node in TopologicalSorter(edges).static_order():
            seen = incoming.copy()
            for other in edges[node]:
                seen.update(reached[other])
            if node in self.children:
                seen = self.children[node].plan_prune(reverse, seen)
            if node in targets:
                event = targets[node]
                if event in seen:
                    self.remove.add(node)
                seen.add(event)
            reached[node] = seen
            result.update(seen)
        return result

    def apply(self, annotated: bool) -> None:
        from cuda.bindings import runtime

        for child in self.children.values():
            child.apply(annotated)
        for bodies in self.conditions.values():
            for body in bodies:
                body.apply(annotated)
        if not self.remove and not self.wrap:
            return

        # Only kernels have nonzero output ports. In particular, NCCL's
        # implicit launch order can record an event at launch completion.
        # Carry that port through any consecutive event nodes we bypass.
        tails: dict[Any, set[tuple[Any, int]]] = {}
        added = set()
        replaced = set()
        for node in TopologicalSorter(self.pred).static_order():
            deps = set()
            before = set()
            for pred in self.pred[node]:
                port = self.ports.get((pred, node), 0)
                if pred not in self.remove:
                    before.add((pred, node, port))
                elif not self.succ[pred].isdisjoint(self.pred[node]):
                    # Another predecessor already carries this dependency.
                    # Propagating it twice makes a chain of launch records
                    # produce quadratically many kernel-to-kernel edges.
                    continue
                if port:
                    deps.add((pred, port))
                else:
                    deps.update(tails[pred])
            if node in self.remove:
                tails[node] = deps
                continue
            head = tail = node
            for event in sorted(self.wrap.get(node, ())):
                wait = _check(runtime.cudaGraphAddEventWaitNode(self.raw, [], 0, event))
                record = _check(
                    runtime.cudaGraphAddEventRecordNode(self.raw, [], 0, event)
                )
                added.update(((wait, head, 0), (tail, record, 0)))
                head, tail = wait, record
            tails[node] = {(tail, 0)}
            after = {
                (p, head, port) for p, port in deps if not port or (p, 0) not in deps
            }
            added.update(after - before)
            replaced.update(before - after)

        for op, edges in (
            (runtime.cudaGraphRemoveDependencies, replaced),
            (runtime.cudaGraphAddDependencies, added),
        ):
            if edges:
                src, dst, ports = zip(*edges)
                data = [runtime.cudaGraphEdgeData() for _ in ports]
                for edge, port in zip(data, ports, strict=True):
                    edge.from_port = port
                _check(op(self.raw, src, dst, data, len(src)))
        for node in self.remove:
            tools_id = (
                _check(runtime.cudaGraphNodeGetToolsId(node)) if annotated else None
            )
            _check(runtime.cudaGraphDestroyNode(node))
            if tools_id is not None:
                remove_node_annotation(tools_id)


def get_nccl_graph_events(
    group: torch.distributed.ProcessGroup | None = None,
) -> list[int]:
    """Discover NCCL graph mixing events on the current device outside capture.

    Returns borrowed ``cudaEvent_t`` handles as Python integers. Keep the process
    group and its communicator alive and unchanged through graph replay.
    With implicit launch ordering, the list includes the launch-order event
    shared by communicators on the same CUDA context.

    The probe warms up and captures a batched send/receive to self. If this is
    the first operation on the group, all ranks must participate. The default
    process group is used when ``group`` is omitted.
    """
    import torch.distributed as dist

    _ensure_cuda_version(
        13050, "NCCL graph hooks require CUDA and cuda-bindings >= 13.5"
    )
    if not dist.is_available() or not dist.is_nccl_available():
        raise RuntimeError("NCCL event discovery requires distributed NCCL support")
    group = dist.distributed_c10d._group_or_default_group(group)
    device = torch.device("cuda", torch.cuda.current_device())
    backend = dist.get_backend_impl(group, device)
    if not backend.name().startswith("nccl"):
        raise ValueError("Expected an NCCL process group")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        src = torch.zeros(1, device=device)
        dst = torch.empty_like(src)
        rank = group.rank()
        ops = [
            dist.P2POp(dist.isend, src, group=group, group_peer=rank),
            dist.P2POp(dist.irecv, dst, group=group, group_peer=rank),
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        stream.synchronize()
        probe = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with torch.cuda.graph(probe, stream=stream):
                for work in dist.batch_isend_irecv(ops):
                    work.wait()
            captured = _Graph(probe.raw_cuda_graph())
            events = set(captured.waits.values())
            if not events or events != set(captured.records.values()):
                raise RuntimeError(
                    "Expected paired NCCL events with graph mixing enabled"
                )
            return sorted(events)
        finally:
            probe.reset()


class NCCLEventNodeGraphHooks:
    """Rewrite CUDA graphs for the supplied NCCL graph mixing events.

    Pass borrowed ``cudaEvent_t`` handles as Python integers. Handles from
    multiple communicators on the same device can be combined. Their owners
    must keep them alive through replay. Construction does no communication.

    Requires CUDA and cuda-bindings 13.5 or newer. Register in this order::

        events = get_nccl_graph_events(group)
        hooks = NCCLEventNodeGraphHooks(events)
        graph = torch.cuda.CUDAGraph()
        graph.register_capture_end_hook(hooks.hoist_conditional_events)
        graph.register_capture_end_hook(hooks.prune_redundant_events)

    Pruning preserves kernel launch dependencies. Hoisting delays the external
    record until the entire conditional completes, even when the branch with
    NCCL work is skipped. Usual NCCL launch ordering rules still apply.
    """

    def __init__(self, events: list[int]) -> None:
        _ensure_cuda_version(
            13050, "NCCL graph hooks require CUDA and cuda-bindings >= 13.5"
        )
        self._events = set(events)

    def hoist_conditional_events(self, graph: torch.cuda.CUDAGraph) -> None:
        """Move paired NCCL events outside their outermost conditional node.

        This includes events in ordinary child graphs nested in a conditional
        body. Leave events in unconditional regions in place.
        """
        root = _Graph(graph.raw_cuda_graph(), self._events)
        root.plan_hoist()
        root.apply(annotated=graph._capture_graph_id is not None)

    def prune_redundant_events(self, graph: torch.cuda.CUDAGraph) -> None:
        """Keep waits with no earlier wait and records with no later record.

        Ordering extends through ordinary child graphs. Conditional bodies are
        analyzed separately because they may be skipped.
        """
        root = _Graph(graph.raw_cuda_graph(), self._events)
        root.plan_prune(False, set())
        root.plan_prune(True, set())
        root.apply(annotated=graph._capture_graph_id is not None)
