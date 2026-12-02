"""Kernels for a region's graph, each with the block pass that puts it in.

A module here holds one kernel (CUDA source compiled by NVRTC at its first
launch, through ``torch.vm._cudnn.compiled`` / ``launch``), the operator that
launches it, and a block pass built on ``vm.swap_checked``: the pass states
which nodes of a graph the operator stands for, and the operator is put in
only where it gives what those nodes gave on the traced run's values; what
stays as traced has a row in ``torch.vm.explain``. (``torch.vm.cudnn_fused``
is the same for cuDNN's fused convolution.)

    from torch.vm import kernels
    passes = (*vm.DEFAULT_PASSES, kernels.fuse_attention, kernels.fuse_linears)

``attention``: attention over a key/value cache whose heads the model
repeats (grouped-query attention), read where the cache is.
``linear``: the matrix products of a few rows (a decode step), those of
one input in one launch.

No kernel keeps anything derived from a tensor it is handed: weights, the
cache and masks are read where they are on every call.
"""

from torch.vm.kernels.attention import fuse_attention, grouped_attention
from torch.vm.kernels.linear import fuse_linears, small_linears, small_swiglu


__all__ = [
    "fuse_attention",
    "fuse_linears",
    "grouped_attention",
    "small_linears",
    "small_swiglu",
]
