from __future__ import annotations

from typing import TYPE_CHECKING

import triton
import triton.language as tl
from cuda.bindings import driver, runtime

import torch
from torch.cuda._utils import _check_cuda_bindings, _check_cuda_bindings_driver


if TYPE_CHECKING:
    from torch._inductor.cudagraph_runtime import _Capture


def complete_dependencies(graph: torch.cuda.CUDAGraph) -> None:
    from torch._inductor.cudagraph_runtime import CaptureDeclined

    handle = graph.raw_cuda_graph()
    count = _check_cuda_bindings(runtime.cudaGraphGetEdges(handle))[-1]
    sources, destinations, edges, _ = _check_cuda_bindings(
        runtime.cudaGraphGetEdges(handle, count)
    )
    for source, destination, edge in zip(sources, destinations, edges):
        if (
            edge.type
            == runtime.cudaGraphDependencyType.cudaGraphDependencyTypeProgrammatic
        ):
            _check_cuda_bindings(
                runtime.cudaGraphRemoveDependencies(
                    handle, [source], [destination], [edge], 1
                )
            )
            _check_cuda_bindings(
                runtime.cudaGraphAddDependencies(
                    handle, [source], [destination], None, 1
                )
            )
        elif edge.type or edge.from_port or edge.to_port:
            raise CaptureDeclined(
                f"unsupported dependency: type={edge.type}, ports={edge.from_port}/{edge.to_port}"
            )


@triton.jit
def _copy_pitched_bytes(
    dst,
    src,
    WIDTH: tl.constexpr,
    HEIGHT: tl.constexpr,
    SRC_PITCH: tl.constexpr,
    DST_PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    rows, columns = offsets // WIDTH, offsets % WIDTH
    values = tl.load(
        src.to(tl.pointer_type(tl.uint8)) + rows * SRC_PITCH + columns,
        rows < HEIGHT,
        other=0,
    )
    tl.store(
        dst.to(tl.pointer_type(tl.uint8)) + rows * DST_PITCH + columns,
        values,
        rows < HEIGHT,
    )


def replace_device_copies(capture: _Capture, stream: torch.cuda.Stream) -> None:
    from torch._inductor.cudagraph_runtime import CaptureDeclined

    graph = capture.graph.raw_cuda_graph()
    for index, node in enumerate(capture.nodes):
        if node["kind"] != "memcpy":
            continue
        if node.get("copy_kind", 3) != 3:
            continue
        if node.get("height", 1) <= 1:
            params = _check_cuda_bindings(
                runtime.cudaGraphMemcpyNodeGetParams(node["node"])
            )
            if params.kind == runtime.cudaMemcpyKind.cudaMemcpyDefault:
                params.kind = runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice
                _check_cuda_bindings(
                    runtime.cudaGraphMemcpyNodeSetParams(node["node"], params)
                )
            continue
        size = node["bytes"]
        grid = (triton.cdiv(size, 1024),)
        kernel = _copy_pitched_bytes
        args = (node["dst"], node["src"])
        kwargs = dict(
            WIDTH=node["width"],
            HEIGHT=node["height"],
            SRC_PITCH=node["src_pitch"],
            DST_PITCH=node["dst_pitch"],
            BLOCK=1024,
        )
        binary = kernel.warmup(*args, **kwargs, grid=grid)
        binary._init_handles()
        temporary = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(temporary, stream=stream):
            kernel[grid](*args, **kwargs)
        copied = torch._C._cuda_graph_runtime_nodes(temporary)
        if len(copied) != 1 or copied[0]["kind"] != "kernel":
            raise CaptureDeclined("device-copy capture did not produce one kernel")
        params = _check_cuda_bindings_driver(
            driver.cuGraphKernelNodeGetParams(copied[0]["node"])
        )
        replacement = _check_cuda_bindings_driver(
            driver.cuGraphAddKernelNode(graph, [], 0, params)
        )
        old = node["node"]
        for query, incoming in (
            (runtime.cudaGraphNodeGetDependencies, True),
            (runtime.cudaGraphNodeGetDependentNodes, False),
        ):
            result = _check_cuda_bindings(query(old))
            count = result[-1]
            if not count:
                continue
            links, edges, count = _check_cuda_bindings(query(old, count))
            if any(edge.from_port or edge.to_port or edge.type for edge in edges):
                raise CaptureDeclined(
                    "device-copy dependency has non-default edge data"
                )
            replacements = [replacement] * count
            sources, destinations = (
                (links, replacements) if incoming else (replacements, links)
            )
            _check_cuda_bindings(
                runtime.cudaGraphAddDependencies(
                    graph, sources, destinations, edges, count
                )
            )
        _check_cuda_bindings(runtime.cudaGraphDestroyNode(old))
        copied[0]["node"] = int(replacement)
        copied[0]["dependencies"] = node["dependencies"]
        capture.nodes[index] = copied[0]
        temporary.reset()
