"""The scales and shifts of the batch norms of a graph, by one operator.
For ``torch.vm.cudnn_fused``.

Interface
  ``bn_affine(params, eps)``: the operator ``vmkernels::bn_affine``.
  ``rows(sizes)``: where each batch norm's columns start in its result and
  how long a row is. ``GROUP``: how many batch norms one call may take.

Guarantees
  Nothing is kept between calls but the compiled kernel, which holds no
  value of a tensor: the four tensors of every batch norm are read where
  they are on each call. What is compiled in is what the caller's graph
  holds as constants: how many channels each batch norm has and its
  ``eps``.

May not assume
  That the kernel exists: where NVRTC cannot make it, for another dtype
  than float32 and bfloat16, off CUDA, or with a convolution's bias among
  the tensors, the same values are computed by PyTorch's operators.
"""

from typing import Any

import torch
from torch.vm import _cudnn


# Batch norm i's scale and shift for channel c: block b of the grid is the
# channels FIRST[b] + thread of batch norm LAYER[b]. The four tensors of each
# batch norm are parameters of the kernel (read where they are on each call).
_AFFINE = """
typedef %(type)s elem;
__device__ __forceinline__ float load(elem h) { %(load)s }
__device__ __forceinline__ elem store(float f) { %(store)s }
extern "C" __global__ void vm_bn_affine(%(params)s, elem* out) {
    static const int LAYER[] = {%(layer)s};
    static const int FIRST[] = {%(first)s};
    static const int K[] = {%(k)s};
    static const int OFF[] = {%(off)s};
    static const float EPS[] = {%(eps)s};
    const int l = LAYER[blockIdx.x];
    const int i = FIRST[blockIdx.x] + threadIdx.x;
    if (i >= K[l] + (-K[l] & 7)) return;
    elem scale = store(0.0f), shift = store(0.0f);
    if (i < K[l]) {
        const elem *g, *b, *m, *v;
        switch (l) {
%(cases)s
            default: return;
        }
        const float s = load(g[i]) * (1.0f / sqrtf(load(v[i]) + EPS[l]));
        scale = store(s);
        shift = store(load(b[i]) - load(m[i]) * s);
    }
    out[OFF[l] + i] = scale;
    out[%(total)d + OFF[l] + i] = shift;
}
"""
_AFFINE_TYPES = {
    torch.float32: ("float", "return h;", "return f;"),
    torch.bfloat16: (
        "unsigned short",
        "return __uint_as_float(((unsigned int)h) << 16);",
        # Round to nearest, ties to even, as PyTorch's conversion does; a NaN stays one.
        "unsigned int u = __float_as_uint(f); if ((u & 0x7fffffffu) > 0x7f800000u) return (elem)0x7fc0; u += 0x7fffu + ((u >> 16) & 1u); return (elem)(u >> 16);",
    ),
}
_THREADS = 256
# How many batch norms one bn_affine takes: four pointers each, and a
# kernel's parameters are at most 4096 bytes.
GROUP = 96
# The compiled kernel (None: NVRTC cannot make it) and its blocks, per
# (device, dtype, sizes, epsilons).
_affine_kernels: dict[tuple[Any, ...], tuple[Any, int]] = {}


def rows(sizes: list[int]) -> tuple[list[int], int]:
    """Where each batch norm's columns start in ``bn_affine``'s result, and
    a row's length: each on a multiple of 8 elements (the fused kernel
    wants filters in multiples of 8 at multiples of 16 bytes)."""
    offsets, total = [], 0
    for k in sizes:
        offsets.append(total)
        total += k + -k % 8
    return offsets, total


def _affine_kernel(
    index: int, dtype: torch.dtype, sizes: tuple[int, ...], eps: tuple[float, ...]
):
    key = (index, dtype, sizes, eps)
    if key not in _affine_kernels:
        offsets, total = rows(list(sizes))
        blocks = [
            (i, at)
            for i, k in enumerate(sizes)
            for at in range(0, k + -k % 8, _THREADS)
        ]
        kind, load, store = _AFFINE_TYPES[dtype]
        case = "            case {0}: g = g{0}; b = b{0}; m = m{0}; v = v{0}; break;"
        source = _AFFINE % {
            "type": kind,
            "load": load,
            "store": store,
            "params": ", ".join(
                f"const elem* {c}{i}" for i in range(len(sizes)) for c in "gbmv"
            ),
            "layer": ", ".join(str(i) for i, _ in blocks),
            "first": ", ".join(str(at) for _, at in blocks),
            "k": ", ".join(map(str, sizes)),
            "off": ", ".join(map(str, offsets)),
            "eps": ", ".join(f"{e!r}f" for e in eps),
            "cases": "\n".join(case.format(i) for i in range(len(sizes))),
            "total": total,
        }
        try:
            with torch.cuda.device(index):
                made = _cudnn.compiled(source, "vm_bn_affine")
        except _cudnn.KernelError:
            made = None
        _affine_kernels[key] = (made, len(blocks))
    return _affine_kernels[key]


@torch.library.custom_op("vmkernels::bn_affine", mutates_args=())
def bn_affine(params: list[torch.Tensor], eps: list[float]) -> torch.Tensor:
    """The scale ``gamma / sqrt(var + eps)`` and the shift ``beta + (bias -
    mean) * scale`` of each of ``len(eps)`` batch norms on their running
    statistics, computed in float32 on every call. ``params``: per batch
    norm its weight, bias, running mean and running variance, or five per
    batch norm, the fifth the bias of the convolution in front of it. The
    result is (2, total) in their dtype, scales over shifts, batch norm i
    from ``rows``' offset, zeros behind its channels up to a multiple
    of 8. ONE kernel launch where the module has a kernel for the dtype
    (float32 and bfloat16 on CUDA, four tensors each)."""
    per = len(params) // len(eps)
    first = params[0]
    sizes = [params[per * i].numel() for i in range(len(eps))]
    offsets, total = rows(sizes)
    if per == 4 and first.is_cuda and first.dtype in _AFFINE_TYPES:
        index = first.device.index
        made, blocks = _affine_kernel(index, first.dtype, tuple(sizes), tuple(eps))
        if made is not None:
            out = torch.empty((2, total), dtype=first.dtype, device=first.device)
            flat = [t if t.is_contiguous() else t.contiguous() for t in params]
            pointers = [_cudnn.address(t) for t in (*flat, out)]
            with torch.cuda.device(index):
                _cudnn.launch(made, blocks, _THREADS, pointers, [], [])
            return out
    out = torch.zeros((2, total), dtype=first.dtype, device=first.device)
    for i, (k, at) in enumerate(zip(sizes, offsets)):
        gamma, beta, mean, var, *bias = (
            t.reshape(-1).float() for t in params[per * i : per * i + per]
        )
        scale = gamma * torch.rsqrt(var + eps[i])
        centre = mean - bias[0] if bias else mean
        out[0, at : at + k] = scale.to(first.dtype)
        out[1, at : at + k] = (beta - centre * scale).to(first.dtype)
    return out


@bn_affine.register_fake
def _(params, eps):
    per = len(params) // len(eps)
    total = rows([params[per * i].numel() for i in range(len(eps))])[1]
    return torch.empty((2, total), dtype=params[0].dtype, device=params[0].device)
