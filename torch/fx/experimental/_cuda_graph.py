import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch._guards import detect_fake_mode
from torch.cuda import graph_annotations
from torch.utils._pytree import tree_iter


@contextmanager
def capture_cuda_graph(
    args: tuple[object, ...], *, allow_missing_kernels: bool
) -> Iterator[None]:
    if detect_fake_mode(args) is not None:
        raise ValueError("make_fx(tracing_mode='cuda_graph') requires real tensors")
    if not torch.cuda.is_available():
        raise RuntimeError("make_fx(tracing_mode='cuda_graph') requires CUDA")
    devices = {
        arg.device
        for arg in tree_iter(args)
        if isinstance(arg, torch.Tensor) and arg.is_cuda
    }
    if len(devices) > 1:
        raise ValueError(f"CUDA graph capture requires a single device, got {devices}")
    device = next(iter(devices), None)
    with torch.cuda.device(device), torch.autograd.set_multithreading_enabled(False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "make_fx cannot start a CUDA graph inside an active capture"
            )
        check_launches = graph_annotations.is_available()
        if not check_launches:
            _report_coverage_failure(
                "make_fx(tracing_mode='cuda_graph') requires CUDA graph annotations "
                "to check for missing launches. Use cuda-bindings and a CUDA driver "
                "or cuda-compat package supporting cudaGraphNodeGetToolsId (13.1+).",
                allow_missing_kernels,
            )
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with torch.cuda.graph(
                graph,
                stream=torch.cuda.Stream(),
                capture_error_mode="relaxed",
                enable_annotations=check_launches,
                annotation_config={"record_py_stacks": True},
            ):
                yield
            if check_launches:
                graph.instantiate()
                _check_cuda_launches(graph, allow_missing_kernels)
        finally:
            graph.reset()


def _check_cuda_launches(
    graph: torch.cuda.CUDAGraph, allow_missing_kernels: bool
) -> None:
    annotations = graph_annotations.get_kernel_annotations()
    stacks = graph_annotations.get_kernel_py_stacks()
    missing: list[str] = []
    for node in graph.get_graph_data()["nodes"]:
        kind = node["node_type"]
        if kind in ("child_graph", "conditional"):
            _report_coverage_failure(
                f"make_fx cannot check launches inside CUDA {kind} node {node['index']}.",
                allow_missing_kernels,
            )
            continue
        if kind not in ("kernel", "memcpy", "memset", "batch_mem_op"):
            continue
        tools_id = node["tools_id"]
        if any("make_fx_op" in a for a in annotations.get(tools_id, ())):
            continue
        name = node["kernel_name"] or kind
        stack = stacks.get(tools_id)
        missing.append(f"{name}\n{stack}" if stack else name)
    if missing:
        _report_coverage_failure(
            "CUDA launches missing from the make_fx graph:\n"
            + "\n".join(missing)
            + "\nWrap the launching function in a torch.library.custom_op.",
            allow_missing_kernels,
        )


def _report_coverage_failure(message: str, allow_missing_kernels: bool) -> None:
    torch._logging.trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "make_fx_missing_cuda_launches",
            "encoding": "string",
        },
        payload_fn=lambda: message,
    )
    if not allow_missing_kernels:
        raise RuntimeError(
            f"{message}\nPass allow_missing_kernels=True to inspect the incomplete trace."
        )
    warnings.warn(
        f"{message}\nThe FX graph may be incomplete and produce incorrect results on replay.",
        RuntimeWarning,
        stacklevel=3,
    )
