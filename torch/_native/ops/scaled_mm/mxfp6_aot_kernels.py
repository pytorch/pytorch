"""Native-AOT builder for the MXFP6 ``_scaled_mm_v2`` kernels (vendored QuACK).

The export tool imports this module with the built torch available and calls
``build(spec)`` once per point of ``aot.kernel_precompile_grid()``.
"""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float6E2M3FN, Float8E8M0FNU, Uint8

from torch._vendor.quack.gemm_default_epi import GemmDefaultSm100
from torch._vendor.quack.gemm_tvm_ffi_utils import (
    make_fake_gemm_tensors,
    make_fake_scheduler_args,
    make_fake_sf_tensor,
)


_OUT_DTYPES = {"bfloat16": BFloat16, "float32": Float32}


class _Mxfp6Gemm:
    """Plain-tensor entry point to one QuACK SM100 block-scaled GEMM.

    QuACK's signature also takes epilogue, scheduler and varlen bundles, which
    the exported C ABI cannot carry, so they are fixed here as QuACK's JIT path
    fixes them. The CLC persistent scheduler's grid ignores max_active_clusters.
    """

    def __init__(self, gemm):
        self.gemm = gemm

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mD: cute.Tensor,
        mSFA: cute.Tensor,
        mSFB: cute.Tensor,
        stream: cuda.CUstream,
    ):
        epi_args = GemmDefaultSm100.EpilogueArguments()
        scheduler_args = make_fake_scheduler_args(False, False, None)
        self.gemm(mA, mB, mD, None, epi_args, scheduler_args, None, stream, mSFA, mSFB)


def build(spec: dict) -> dict:
    tile = (spec["tile_m"], spec["tile_n"])
    cluster = (spec["cluster_m"], spec["cluster_n"])
    gemm = GemmDefaultSm100(
        Float32,
        Uint8,
        tile,
        (*cluster, 1),
        use_clc_persistence=True,
        sf_vec_size=32,
        a_mma_dtype=Float6E2M3FN,
        b_mma_dtype=Float6E2M3FN,
    )
    # B crosses in the caller's (K, N) orientation.
    gemm.b_transposed = True
    # A [M, 3K/4] and B [3K/4, N] packed fp6 bytes, D [M, N].
    mA, mB, mD, *_ = make_fake_gemm_tensors(
        Uint8,
        Uint8,
        _OUT_DTYPES[spec["out_dtype"]],
        None,
        "k",
        "k",
        "n",
        None,
        batched=False,
        b_kn=True,
        a_mma_dtype=Float6E2M3FN,
        b_mma_dtype=Float6E2M3FN,
    )
    sf = {"dynamic_sizes": [0, 1], "dynamic_strides": [0, 1], "read_only": True}
    return {
        "prefix": f"scaled_mm_mxfp6_{spec['out_dtype']}_t{tile[0]}x{tile[1]}"
        f"_c{cluster[0]}x{cluster[1]}",
        "fn": _Mxfp6Gemm(gemm),
        "fake_args": [
            mA,
            mB,
            mD,
            make_fake_sf_tensor(Float8E8M0FNU, None),
            make_fake_sf_tensor(Float8E8M0FNU, None),
            cute.runtime.make_fake_stream(),
        ],
        "tensor_args": [
            {
                "name": "mA",
                "dynamic_sizes": [0, 1],
                "dynamic_strides": [0],
                "read_only": True,
            },
            {
                "name": "mB",
                "dynamic_sizes": [0, 1],
                "dynamic_strides": [1],
                "read_only": True,
            },
            {"name": "mD", "dynamic_sizes": [0, 1], "dynamic_strides": [0]},
            {"name": "mSFA", **sf},
            {"name": "mSFB", **sf},
        ],
    }
