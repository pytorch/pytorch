from __future__ import annotations

import functools
import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any, TYPE_CHECKING

import torch

from ... import config as inductor_config
from ...kernel.mm_grouped import gluon_grouped_mm_template
from ...kernel_inputs import GroupedMMKernelInputs, KernelInputs
from ...utils import can_use_tma, get_num_sms, has_free_symbols
from ...virtualized import V
from .gemm import GemmMaxAutotuneTemplateConfigHeuristics
from .registry import register_template_heuristic


if TYPE_CHECKING:
    from collections.abc import Generator


@dataclass(frozen=True)
class GluonGroupedMMConfig:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    NUM_LOAD_BUFFERS: int
    NUM_ACC_BUFFERS: int
    NUM_STORE_WARPS: int = 4
    GROUP_SIZE_N: int = 1
    USE_TMA_STORE: bool = False
    USE_TWO_CTA: bool = False


def get_epilogue_subtile(
    BLOCK_M: int, BLOCK_N: int, use_tma_store: bool, use_two_cta: bool
) -> tuple[int, int]:
    # The TMA store goes out in EPILOGUE_N wide slices through a ring of
    # EPILOGUE_STAGES staging buffers. A 2-CTA BLOCK_M=64 accumulator can't
    # be sliced along N (Triton's examples/gluon/03-matmul-multicta.py).
    if not use_tma_store or (use_two_cta and BLOCK_M == 64):
        return BLOCK_N, 1
    epilogue_n = min(BLOCK_N, 32)
    return epilogue_n, min(4, BLOCK_N // epilogue_n)


def get_buffer_counts(
    BLOCK_M: int,
    BLOCK_N: int,
    BLOCK_K: int,
    dtype: torch.dtype,
    use_tma_store: bool,
    use_two_cta: bool,
) -> tuple[int, int] | None:
    """
    Return the largest (NUM_LOAD_BUFFERS, NUM_ACC_BUFFERS) that fit, load
    buffers first, or None if the block doesn't fit in shared memory.

    Pipeline depth dominates: one CTA per SM leaves no spare warps to hide
    load latency.
    """
    tmem_columns = 512
    compiler_overhead = 256
    barrier_bytes = 2 * 8  # each buffer has two barriers

    a_bytes = BLOCK_M * BLOCK_K * dtype.itemsize
    b_bytes = BLOCK_N * BLOCK_K * dtype.itemsize // (2 if use_two_cta else 1)
    load_bytes = a_bytes + b_bytes + barrier_bytes
    smem = 227 * 1024 - compiler_overhead
    if use_tma_store:
        epilogue_n, epilogue_stages = get_epilogue_subtile(
            BLOCK_M, BLOCK_N, use_tma_store, use_two_cta
        )
        smem -= BLOCK_M * epilogue_n * epilogue_stages * dtype.itemsize

    num_load_buffers = (smem - barrier_bytes) // load_bytes
    if num_load_buffers < 1:
        return None
    smem -= num_load_buffers * load_bytes
    return num_load_buffers, min(tmem_columns // BLOCK_N, smem // barrier_bytes, 8)


@functools.cache
def get_grouped_mm_configs(
    dtype_AB,
    k_is_varying: bool = False,
) -> list[GluonGroupedMMConfig]:
    """
    Returns the configuration set for the Gluon Grouped MM kernel.

    Args:
        dtype_AB: Data type for A and B matrices
        k_is_varying: Whether offs partitions K

    Returns:
        List of GluonGroupedMMConfig objects
    """
    # NUM_STORE_WARPS follows the store: the sliced TMA store is fastest
    # with 4 warps, the pointer store keeps 8 since it holds the whole
    # tile in registers. The deepest pipeline that fits won on every
    # shape tried, so neither earns a search dimension. BLOCK_K=32 only
    # wins when offs partitions K, where a group's K can be far smaller
    # than the tile. The store is searched both ways: TMA needs a C
    # staging buffer, which costs a pipeline stage, so which wins is
    # shape-dependent.
    #
    # No EXHAUSTIVE variant: a wider space (more BLOCK_K/BLOCK_M/
    # BLOCK_N/GROUP_SIZE_N values) measured no improvement over this.
    block_combos = [
        (64, 32),
        (64, 64),
        (64, 128),
        (64, 256),
        (128, 64),
        (128, 128),
        (128, 256),
    ]
    BLOCK_K_vals = [32, 64, 128] if k_is_varying else [64, 128]
    GROUP_SIZE_N_vals = [1, 8]
    USE_TMA_STORE_vals = [False, True]
    USE_TWO_CTA_vals = [False, True]

    configs = []
    for (
        (BLOCK_M, BLOCK_N),
        BLOCK_K,
        group_size_n,
        use_tma_store,
        use_two_cta,
    ) in itertools.product(
        block_combos,
        BLOCK_K_vals,
        GROUP_SIZE_N_vals,
        USE_TMA_STORE_vals,
        USE_TWO_CTA_vals,
    ):
        buffer_counts = get_buffer_counts(
            BLOCK_M, BLOCK_N, BLOCK_K, dtype_AB, use_tma_store, use_two_cta
        )
        if buffer_counts is None:
            continue
        num_load_buffers, num_acc_buffers = buffer_counts
        configs.append(
            GluonGroupedMMConfig(
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                NUM_LOAD_BUFFERS=num_load_buffers,
                NUM_ACC_BUFFERS=num_acc_buffers,
                NUM_STORE_WARPS=4 if use_tma_store else 8,
                GROUP_SIZE_N=group_size_n,
                USE_TMA_STORE=use_tma_store,
                USE_TWO_CTA=use_two_cta,
            )
        )

    return configs


def prune_grouped_mm_configs(
    configs: list[GluonGroupedMMConfig],
    G: int,
    M: int,
    N: int,
    K: int,
    a_is_2d: bool,
    b_is_2d: bool,
    num_sms: int,
) -> list[GluonGroupedMMConfig]:
    # Average per-group extents; the ragged dimension is split across G.
    groups = max(G, 1)
    m_g = M / groups if a_is_2d and not b_is_2d else M
    n_g = N / groups if b_is_2d and not a_is_2d else N
    k_g = K / groups if a_is_2d and b_is_2d else K

    # Padded tiles up to 128 still win on tiny extents, so they are never pruned.
    min_m = max(min(c.BLOCK_M for c in configs), 128)
    min_n = max(min(c.BLOCK_N for c in configs), 128)
    min_k = min(c.BLOCK_K for c in configs)
    many_waves = (
        m_g >= 128
        and n_g >= 128
        and (G * math.ceil(m_g / 128) * math.ceil(n_g / 256) >= 4 * num_sms)
    )

    def keep(c: GluonGroupedMMConfig) -> bool:
        tile_m = c.BLOCK_M * (2 if c.USE_TWO_CTA else 1)
        # A tile covering the extent even at half its size only adds padding.
        if (tile_m > min_m or c.USE_TWO_CTA) and m_g <= tile_m / 2:
            return False
        if c.BLOCK_N > min_n and n_g <= c.BLOCK_N / 2:
            return False
        if c.BLOCK_K > min_k and k_g <= c.BLOCK_K / 2:
            return False
        # With several full waves of work, small tiles only lose data reuse.
        return not (many_waves and c.BLOCK_M * c.BLOCK_N < 128 * 128)

    return [c for c in configs if keep(c)] or configs


@register_template_heuristic(
    gluon_grouped_mm_template.uid,
    "cuda",
    register=torch.version.hip is None,
)
class GluonGroupedMMTemplateConfigHeuristic(GemmMaxAutotuneTemplateConfigHeuristics):
    """Gluon grouped MM template heuristic for CUDA. Expects GroupedMMKernelInputs."""

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, GroupedMMKernelInputs):
            raise AssertionError("Expect GroupedMMKernelInputs")
        mat_a, mat_b = kernel_inputs.mat1mat2()
        dtype_AB = kernel_inputs.dtype()
        a_is_2d = len(mat_a.get_size()) == 2
        b_is_2d = len(mat_b.get_size()) == 2
        template_kwargs = {
            "A_IS_2D": a_is_2d,
            "B_IS_2D": b_is_2d,
            "A_IS_K_MAJOR": mat_a.get_stride()[-1] == 1,
            "B_IS_K_MAJOR": mat_b.get_stride()[-2] == 1,
        }

        # Both stores are autotuned, regardless of triton.enable_template_tma_store.
        # When N varies, a TMA store needs 16-byte aligned group offsets. Eager needs
        # them only for bf16, so don't add the requirement for other dtypes.
        n_is_varying = b_is_2d and not a_is_2d
        can_use_tma_store = (
            not n_is_varying or dtype_AB == torch.bfloat16
        ) and can_use_tma(output_layout=kernel_inputs.output_layout(), add_guards=True)
        # Lazy compile launches without a cluster.
        lazy_cpp_wrapper = (
            V.graph.cpp_wrapper
            and inductor_config.triton.autotune_at_compile_time is False
        )

        g = kernel_inputs.num_groups()
        m, n, k = kernel_inputs.mnk_symbolic()
        num_sms = get_num_sms()
        configs = get_grouped_mm_configs(
            dtype_AB=dtype_AB, k_is_varying=a_is_2d and b_is_2d
        )
        if not has_free_symbols((g, m, n, k)):
            configs = prune_grouped_mm_configs(
                configs, int(g), int(m), int(n), int(k), a_is_2d, b_is_2d, num_sms
            )

        for c in configs:
            if c.USE_TMA_STORE and not can_use_tma_store:
                continue
            if c.USE_TWO_CTA and lazy_cpp_wrapper:
                continue
            num_ctas = 2 if c.USE_TWO_CTA else 1
            epilogue_n, epilogue_stages = get_epilogue_subtile(
                c.BLOCK_M, c.BLOCK_N, c.USE_TMA_STORE, c.USE_TWO_CTA
            )
            yield {
                **template_kwargs,
                **asdict(c),
                "EPILOGUE_N": epilogue_n,
                "EPILOGUE_STAGES": epilogue_stages,
                "NUM_PROGRAMS": num_sms // num_ctas,
                # Dummy value; NUM_LOAD_BUFFERS/NUM_ACC_BUFFERS drive pipelining instead.
                "num_stages": 1,
                "num_warps": c.NUM_STORE_WARPS,
                "num_ctas": num_ctas,
            }
