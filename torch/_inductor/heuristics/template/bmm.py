"""Template heuristics for batched matrix multiplication."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

import torch
from torch._inductor.heuristics.registry import register_template_heuristic

from ... import config, ir
from ...autows_utils import has_two_ctas, meta_ws_enabled
from ...kernel.bmm import (
    BLACKWELL_BMM_MAX_AUTOTUNE_CONFIGS,
    blackwell_ws_persistent_tma_bmm_template,
    is_blackwell_bmm_2cta_compatible,
)
from ...kernel_inputs import KernelInputs, MMKernelInputs
from ...utils import can_use_tma, get_num_sms, has_free_symbols
from .base import TemplateConfigHeuristics
from .triton import mm_allow_tf32
from .triton_addmm import AddMMConfigMixin


if TYPE_CHECKING:
    from collections.abc import Generator


@register_template_heuristic(
    blackwell_ws_persistent_tma_bmm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="bmm",
)
class CUDABlackwellBMMTemplateConfigHeuristic(TemplateConfigHeuristics):
    """Bounded configs for the Blackwell persistent-TMA BMM template."""

    bmm_configs = BLACKWELL_BMM_MAX_AUTOTUNE_CONFIGS

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"{self.__class__.__name__} requires MMKernelInputs")

        mat1, mat2 = kernel_inputs.mat1mat2()
        # aten.bmm is rank-3 by contract; matmul on higher ranks is reshaped to
        # bmm and anything with a 2D operand lowers to mm before reaching here.
        if len(mat1.get_size()) != 3 or len(mat2.get_size()) != 3:
            raise AssertionError("Blackwell BMM requires rank-3 operands")

        mat1_size = mat1.get_size()
        mat2_size = mat2.get_size()
        sizes = (*mat1_size, *mat2_size)
        # The current bounded configs require concrete dimensions, and CUDA
        # tensor-map dimensions must be positive. Static sizes can still carry
        # symbolic strides, e.g. a slice of a dynamic tensor.
        if has_free_symbols(
            (*sizes, *mat1.get_stride(), *mat2.get_stride())
        ) or has_free_symbols((mat1.get_layout().offset, mat2.get_layout().offset)):
            return

        batch, m, k = map(int, mat1_size)
        batch_b, k_b, n = map(int, mat2_size)
        if min(batch, m, n, k) <= 0:
            return

        # Ordinary operands use rank-3 TMA descriptors; stride-zero broadcast
        # operands use one shared rank-2 descriptor. In either case every
        # matrix-leading stride and batch base, including a slice's storage
        # offset, must retain TMA's 16-byte alignment. can_use_tma checks the
        # strides and is_unaligned the offset.
        if (
            not can_use_tma(mat1, mat2)
            or ir.is_unaligned(mat1)
            or ir.is_unaligned(mat2)
        ):
            return

        if batch != batch_b or k != k_b:
            raise NotImplementedError(
                "Blackwell BMM does not broadcast logical batches"
            )

        a_row_major = mat1.get_stride()[2] == 1
        a_col_major = mat1.get_stride()[1] == 1

        b_row_major = mat2.get_stride()[2] == 1
        b_col_major = mat2.get_stride()[1] == 1

        # e.g. a batch-innermost layout: TMA needs a contiguous matrix dim.
        if not (a_row_major or a_col_major) or not (b_row_major or b_col_major):
            return

        a_broadcast = int(mat1.get_stride()[0]) == 0
        b_broadcast = int(mat2.get_stride()[0]) == 0
        # Host descriptors are built from the base buffer, so they cannot carry a
        # storage offset, and one aliased kernel arg cannot hold a descriptor and
        # anything else (the other operand, or a baddbmm bias).
        host_tma_nodes = [
            node
            for node, broadcast in ((mat1, a_broadcast), (mat2, b_broadcast))
            if not broadcast
        ]
        # Count by name, not identity: baddbmm(a, a, b) passes the same node as
        # bias and mat1.
        input_names = [node.get_name() for node in kernel_inputs.nodes()]
        host_side_tma = (
            config.triton.enable_host_side_tma
            and all(node.get_layout().offset == 0 for node in host_tma_nodes)
            and all(input_names.count(node.get_name()) == 1 for node in host_tma_nodes)
        )

        output_layout = kernel_inputs.output_layout()
        flatten_output = len(output_layout.size) == 2
        rank3_output = len(output_layout.size) == 3
        tma_store = config.triton.enable_template_tma_store and can_use_tma(
            output_layout=output_layout
        )
        descriptor_options = {
            "BATCH_SIZE": batch,
            "LOGICAL_M": m,
            "LOGICAL_N": n,
            "DESCRIPTOR_K": k,
            "A_BATCH_STRIDE": int(mat1.get_stride()[0]),
            "B_BATCH_STRIDE": int(mat2.get_stride()[0]),
            "K_BATCH_OFFSET": 0,
            "A_M_STRIDE": int(mat1.get_stride()[1]),
            "A_K_STRIDE": int(mat1.get_stride()[2]),
            "B_K_STRIDE": int(mat2.get_stride()[1]),
            "B_N_STRIDE": int(mat2.get_stride()[2]),
            "OUTPUT_BATCH_ROWS": m,
            "NUM_SMS": get_num_sms(),
            "HOST_SIDE_TMA": host_side_tma,
            "A_ROW_MAJOR": a_row_major,
            "B_ROW_MAJOR": b_row_major,
            "A_BROADCAST_BATCH": a_broadcast,
            "B_BROADCAST_BATCH": b_broadcast,
            "VIRTUAL_BATCH": False,
            "FLATTEN_OUTPUT": flatten_output,
        }
        use_meta_ws = meta_ws_enabled()
        for candidate in self.bmm_configs:
            # Meta autoWS data partitioning offsets the batch coordinate of a
            # rank-3 A descriptor load instead of M, so only a broadcast
            # (rank-2) A may be partitioned.
            if candidate.data_partition_factor > 1 and not a_broadcast:
                continue
            # A flattened output has no batch boundary, so an M tail tile would
            # overwrite the leading rows of the next batch.
            if flatten_output and m % candidate.block_m != 0:
                continue
            two_ctas = use_meta_ws and candidate.two_ctas and has_two_ctas()
            if two_ctas and not is_blackwell_bmm_2cta_compatible(
                output_batch_rows=m,
                block_m=candidate.block_m,
                flatten_output=flatten_output,
                tma_store=tma_store,
            ):
                continue
            template_kwargs = {
                "BLOCK_M": candidate.block_m,
                "BLOCK_N": candidate.block_n,
                "BLOCK_K": candidate.block_k,
                "K_TILES": math.ceil(k / candidate.block_k),
                "GROUP_M": 8,
                "num_stages": candidate.num_stages,
                "num_warps": candidate.num_warps,
                "EPILOGUE_SUBTILE": candidate.epilogue_subtile,
                "USE_META_WS": use_meta_ws,
                "WARP_SPECIALIZE": True,
                "FLATTEN": not use_meta_ws,
                "DATA_PARTITION_FACTOR": candidate.data_partition_factor,
                "SEPARATE_EPILOGUE_STORE": candidate.separate_epilogue_store,
                "TWO_CTAS": two_ctas,
                "RANK3_TMA_OUTPUT": tma_store and rank3_output,
                "tma_store": tma_store,
                **descriptor_options,
            }
            if two_ctas:
                # The kernel strides by NUM_SMS, so it must be the even worker
                # count the grid launches; an odd count would skip tiles.
                template_kwargs["NUM_SMS"] = get_num_sms(two_ctas=True)
                template_kwargs["ctas_per_cga"] = (2, 1, 1)
            template_kwargs["USE_CLC"] = self._use_clc(batch, m, n, template_kwargs)
            template_kwargs["TILE_PREFETCH_DEPTH"] = (
                min(
                    64,
                    max(1, config.triton.blackwell_persistent_clc_tile_prefetch_depth),
                )
                if template_kwargs["USE_CLC"]
                else 1
            )
            yield template_kwargs

    @staticmethod
    def _use_clc(
        batch: int | sympy.Expr,
        m: int | sympy.Expr,
        n: int,
        template_kwargs: dict[str, Any],
    ) -> bool:
        """Whether to schedule this config's tiles with CLC
        (config.triton.blackwell_persistent_clc; 2-CTA configs also need
        config.triton.blackwell_persistent_clc_two_ctas), as for the mm template: the CLC loop needs autoWS, a single K tile has
        no K loop to pipeline under it, one wave of tiles gains nothing over the
        static schedule, and an SM carveout keeps the static grid that honors
        it. A dynamic batch or M is
        judged at its hint. A fused batch-sum epilogue needs the static tile
        order, so its kernel is rendered static (see
        epilogue_needs_static_tile_order)."""
        two_ctas = template_kwargs["TWO_CTAS"]
        if not (
            config.triton.blackwell_persistent_clc
            and (config.triton.blackwell_persistent_clc_two_ctas or not two_ctas)
            and template_kwargs["USE_META_WS"]
            # Triton drops warp specialization below these.
            and template_kwargs["num_warps"] >= 4
            and template_kwargs["num_stages"] >= 2
            and template_kwargs["K_TILES"] > 1
            and not torch._C._get_sm_carveout_experimental()
        ):
            return False
        batch, m = (
            x if isinstance(x, int) else V.graph.sizevars.optimization_hint(x)
            for x in (batch, m)
        )
        grid_m = math.ceil(m / template_kwargs["BLOCK_M"])
        if two_ctas:
            grid_m = (grid_m + 1) // 2 * 2
        tiles = batch * grid_m * math.ceil(n / template_kwargs["BLOCK_N"])
        return tiles > get_num_sms(two_ctas=two_ctas)

    def get_extra_kwargs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> dict[str, Any]:
        if not isinstance(kernel_inputs, MMKernelInputs):
            raise AssertionError(f"{self.__class__.__name__} requires MMKernelInputs")
        m, n, k = kernel_inputs.mnk_symbolic()
        dtype = kernel_inputs.mat1mat2()[0].get_dtype()
        # Skip the gate (and its guard) when this template yields no configs.
        allow_tf32 = self.should_run(kernel_inputs) and mm_allow_tf32(
            m, n, k, kernel_inputs.device(), dtype
        )
        return {"ALLOW_TF32": allow_tf32}


@register_template_heuristic(
    blackwell_ws_persistent_tma_bmm_template.uid,
    "cuda",
    register=torch.version.hip is None,
    op_name="baddbmm",
)
class CUDABlackwellBaddbmmTemplateConfigHeuristic(
    AddMMConfigMixin, CUDABlackwellBMMTemplateConfigHeuristic
):
    """Blackwell BMM configs with the baddbmm bias applied in the epilogue."""
