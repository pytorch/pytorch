# mypy: allow-untyped-defs
import math

import torch

from .. import ir, lowering as L
from ..select_algorithm import SymbolicGridFn, TritonTemplate
from ..utils import cudnn_batch_norm_use_single_read
from ..virtualized import V
from .cuda_batch_norm import cuda_bn_statistics_grid
from .cuda_native_sum import _generate
from .mm_common import load_kernel_template


cudnn_bn_statistics_template = TritonTemplate(
    name="cudnn_bn_statistics",
    grid=cuda_bn_statistics_grid,
    source=load_kernel_template("triton_cudnn_bn_statistics"),
)


@SymbolicGridFn
def cudnn_bn_nhwc_grid(*args):
    meta = args[-1]
    tiles = (meta["C"] + meta["TILE"] - 1) // meta["TILE"]
    return (tiles, 1, 1) if meta["FINAL"] else (meta["PARTS"], tiles, 1)


cudnn_bn_nhwc_template = TritonTemplate(
    name="cudnn_bn_nhwc",
    grid=cudnn_bn_nhwc_grid,
    source=load_kernel_template("triton_cudnn_bn_nhwc"),
)


def cudnn_bn_statistics(input, running_mean, running_var, momentum, eps):
    r"""Generate cuDNN training statistics and functional running-stat updates."""
    from torch._prims_common import suggest_memory_format

    device = input.get_device()
    if device is None:
        raise AssertionError(f"Expected non-None values, got {device=}")
    node = V.graph.current_node.args[0]
    if not isinstance(node, torch.fx.Node):
        raise AssertionError(f"Expected torch.fx.Node, got {type(node)!r}")
    value = node.meta["val"]
    channels_last = input.get_dtype() != torch.float64 and suggest_memory_format(
        value
    ) in (
        torch.channels_last,
        torch.channels_last_3d,
    )
    input = (
        L.constrain_to_fake_tensor(input, value)
        if channels_last
        else ir.ExternKernel.require_contiguous(input)
    )
    shape = [V.graph.sizevars.guard_int(size) for size in input.get_size()]
    n, c, spatial = shape[0], shape[1], math.prod(shape[2:])
    dtype = torch.float64 if input.get_dtype() == torch.float64 else torch.float32
    vec = 2 if input.get_dtype() == torch.float16 and spatial % 2 == 0 else 1
    welford = not cudnn_batch_norm_use_single_read(
        input.get_dtype(), n, spatial, device
    )
    bw = 512 if n == 1 or spatial >= 4096 else 128 if spatial >= 1024 else 32
    if running_mean is None:
        running_mean = L.full([c], 0, dtype=dtype, device=device)
    if running_var is None:
        running_var = L.full([c], 1, dtype=dtype, device=device)
    running_mean = ir.ExternKernel.require_contiguous(running_mean)
    running_var = ir.ExternKernel.require_contiguous(running_var)
    for value in (input, running_mean, running_var):
        value.realize()
    if channels_last:
        vec = 4 if c % 4 == 0 else 1
        tile = (4 if c < 4 else 16) * vec
        samples = 5 if input.get_dtype() == torch.float16 else 2
        span = samples * 512 * vec // tile
        parts = min(256, (n * spatial + span - 1) // span)
        options = dict(
            RANK=len(shape), C=c, TILE=tile, VEC=vec, SAMPLES=samples, PARTS=parts
        )
        partial = _generate(
            cudnn_bn_nhwc_template,
            input_nodes=(input,),
            layout=ir.FixedLayout(device, dtype, [3, parts, c]),
            num_warps=16,
            FINAL=False,
            **options,
        )
        output = _generate(
            cudnn_bn_nhwc_template,
            input_nodes=(input, partial, running_mean, running_var),
            layout=ir.FixedLayout(device, dtype, [4, c]),
            num_warps=16,
            FINAL=True,
            EPS=eps,
            MOMENTUM=momentum,
            **options,
        )
        return tuple(L.clone(L.select(output, 0, row)) for row in range(4))
    output = _generate(
        cudnn_bn_statistics_template,
        input_nodes=(input, running_mean, running_var),
        layout=ir.FixedLayout(device, dtype, [4, c]),
        num_warps=16,
        RANK=len(shape),
        C=c,
        WELFORD=welford,
        VEC=vec,
        BW=bw,
        EPS=eps,
        MOMENTUM=momentum,
    )
    return tuple(L.clone(L.select(output, 0, row)) for row in range(4))
