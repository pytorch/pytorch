from __future__ import annotations

from typing import Any, TYPE_CHECKING

from torch._inductor import config as inductor_config
from torch._inductor.heuristics.registry import register_template_heuristic

from ...kernel.bmm import aten_baddbmm, aten_baddbmm_dtype, aten_bmm, aten_bmm_dtype
from ...kernel.mm import (
    aten__fp8_mm,
    aten__fp8_mm_v2,
    aten__int_mm,
    aten_addmm,
    aten_addmm_dtype,
    aten_bias_addmm,
    aten_mm,
    aten_mm_dtype,
)
from ...kernel.mm_plus_mm import aten_mm_plus_mm
from .base import TemplateConfigHeuristics
from .gemm import GemmMaxAutotuneTemplateConfigHeuristics


if TYPE_CHECKING:
    from collections.abc import Generator

    from ...kernel_inputs import KernelInputs


# These are all labeled as device type None to indicate that they
# are valid for all device types
@register_template_heuristic(aten_mm.uid, None)
@register_template_heuristic(aten_mm_dtype.uid, "cpu")
@register_template_heuristic(aten_mm_dtype.uid, "cuda")
@register_template_heuristic(aten_mm_dtype.uid, "xpu")
@register_template_heuristic(aten__fp8_mm.uid, None)
@register_template_heuristic(aten__fp8_mm_v2.uid, None)
@register_template_heuristic(aten__int_mm.uid, None)
@register_template_heuristic(aten_bmm.uid, None)
@register_template_heuristic(aten_mm_plus_mm.uid, None)
# The out_dtype overloads have CPU, CUDA and XPU kernels only.
@register_template_heuristic(aten_bmm_dtype.uid, "cpu")
@register_template_heuristic(aten_bmm_dtype.uid, "cuda")
@register_template_heuristic(aten_bmm_dtype.uid, "xpu")
class ATenConfigHeuristics(TemplateConfigHeuristics):
    """
    Pseudo heuristic to make ATen choices go through the same flow as other templates

    This is a single choice without kwargs

    If you want to use this with an ATen choice that has kwargs, just subclass
    """

    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> Generator[dict[str, Any], None, None]:
        yield dict()


# None here indicates that this is valid for all device types on that op
# Note (None, op) takes precedence over (device_type, None)
@register_template_heuristic(aten_addmm.uid, None, op_name="addmm")
@register_template_heuristic(aten_addmm_dtype.uid, "cpu", op_name="addmm")
@register_template_heuristic(aten_addmm_dtype.uid, "cuda", op_name="addmm")
@register_template_heuristic(aten_addmm_dtype.uid, "xpu", op_name="addmm")
@register_template_heuristic(aten_baddbmm.uid, None, op_name="baddbmm")
@register_template_heuristic(aten_baddbmm_dtype.uid, "cpu", op_name="baddbmm")
@register_template_heuristic(aten_baddbmm_dtype.uid, "cuda", op_name="baddbmm")
@register_template_heuristic(aten_baddbmm_dtype.uid, "xpu", op_name="baddbmm")
class ATenAddMMConfigHeuristics(ATenConfigHeuristics):
    def get_extra_kwargs(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> dict[str, Any]:
        kwargs = super().get_extra_kwargs(kernel_inputs, op_name)
        alpha = kernel_inputs.get_scalar("alpha")
        beta = kernel_inputs.get_scalar("beta")
        return {
            **kwargs,
            "alpha": alpha,
            "beta": beta,
        }


@register_template_heuristic(aten_bias_addmm.uid, None, op_name="addmm")
class ATenBiasAddMMConfigHeuristics(
    ATenAddMMConfigHeuristics, GemmMaxAutotuneTemplateConfigHeuristics
):
    def _get_template_configs_impl(
        self,
        kernel_inputs: KernelInputs,
        op_name: str,
    ) -> Generator[dict[str, Any], None, None]:
        nodes = kernel_inputs.nodes()
        # for addmm, bias is the first input
        bias = nodes[0]
        if not (
            len(bias.get_size()) == 2
            and bias.get_stride()[0] == 0
            and inductor_config.triton.autotune_cublasLt
        ):
            raise AssertionError(
                "Expected 2D bias with stride[0]==0 and autotune_cublasLt enabled"
            )
        yield from super()._get_template_configs_impl(kernel_inputs, op_name)
