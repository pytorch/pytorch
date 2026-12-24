# mypy: allow-untyped-defs
import logging
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from torch._dynamo.utils import counters
from torch._inductor.codegen.cutedsl.cutedsl_template import CuteDSLTemplate
from torch._inductor.codegen.flydsl.flydsl_template import FlyDSLTemplate
from torch._inductor.codegen.gluon.gluon_template import GluonTemplate
from torch._inductor.heuristics.template.cutedsl import get_groupgemm_configs
from torch._inductor.runtime.triton_compat import tl
from torch._inductor.virtualized import V
from torch.nn.functional import ScalingType, SwizzleType
from torch.utils._triton import has_triton

from .. import config as inductor_config
from ..codegen.wrapper import PythonWrapperCodegen
from ..ir import ChoiceCaller, FlexibleLayout, is_unaligned, Layout, TensorBox
from ..lowering import fallback_handler, register_lowering
from ..select_algorithm import (
    autotune_select_algorithm,
    ExternKernelChoice,
    realize_inputs,
    TritonTemplate,
)
from ..utils import (
    _descriptor_shape_fits_in_int32,
    _descriptor_shapes_fit_in_int32,
    _tma_descriptor_max_offset_fits_in_int32,
    can_use_tma,
    flydsl_device_properties,
    flydsl_xcc_count,
    get_gpu_shared_memory,
    get_num_sms,
    GPU_ALIGN_BYTES,
    has_free_symbols,
    is_bf16x9_matmul,
    use_aten_gemm_kernels,
    use_blackwell_cutedsl_grouped_mm,
    use_flydsl_gemm_template,
    use_nv_universal_gemm_template,
    use_triton_template,
)
from .mm_common import (
    _fits_int32_buffer_span,
    _is_static_problem,
    check_supported_striding,
    load_kernel_template,
    persistent_gluon_grouped_mm_grid,
    persistent_grouped_mm_grid,
)


log = logging.getLogger(__name__)
aten = torch.ops.aten


@dataclass
class Config:
    kwargs: dict[str, int]
    num_stages: int
    num_warps: int
    num_ctas: int = 1


_NV_CONFIGS = [
    Config(
        {
            "BLOCK_M": block_size_m,
            "BLOCK_N": block_size_n,
            "BLOCK_K": block_size_k,
        },
        num_stages=num_stages,
        num_warps=num_warps,
    )
    for block_size_m in [16, 32, 64, 128]
    for block_size_n in [64, 128, 256]
    for block_size_k in [64, 128, 256]
    for num_stages in [3, 4]
    for num_warps in [4, 8]
]


def grouped_mm_configs():
    return _NV_CONFIGS


def early_config_prune(g, m, dtsize, configs, named_args):
    pruned_configs = []
    for config in configs:
        kw = config.kwargs
        BLOCK_M, BLOCK_N, BLOCK_K, num_stages = (
            kw["BLOCK_M"],
            kw["BLOCK_N"],
            kw["BLOCK_K"],
            config.num_stages,
        )

        # 1. Prune NV configs depending on g and m.
        if not has_free_symbols((g, m)):
            a_is_2d, b_is_2d = named_args["A_IS_2D"], named_args["B_IS_2D"]
            m_avg = m // g if a_is_2d and not b_is_2d else m
            if m_avg <= 16:
                if BLOCK_M > 32:
                    continue
            elif m_avg <= 32:
                if BLOCK_M > 64:
                    continue
            elif m_avg <= 64:
                if BLOCK_M <= 16:
                    continue
            else:
                if BLOCK_M <= 32:
                    continue

        # 2. make sure we have enough smem
        max_shared_memory = get_gpu_shared_memory()

        required_shared_memory = (BLOCK_M + BLOCK_N) * BLOCK_K * num_stages * dtsize
        if required_shared_memory > max_shared_memory:
            continue

        pruned_configs.append(config)

    return pruned_configs


def gluon_grouped_mm_configs(dtype_AB, g, m, n, k, a_is_2d, b_is_2d):
    from torch._inductor.heuristics.template.gluon import (
        get_epilogue_subtile,
        get_grouped_mm_configs,
        prune_grouped_mm_configs,
    )

    gluon_configs = get_grouped_mm_configs(
        dtype_AB=dtype_AB,
        k_is_varying=a_is_2d and b_is_2d,
    )
    if not has_free_symbols((g, m, n, k)):
        gluon_configs = prune_grouped_mm_configs(
            gluon_configs,
            int(g),
            int(m),
            int(n),
            int(k),
            a_is_2d,
            b_is_2d,
            get_num_sms(),
        )

    configs = []
    for gluon_config in gluon_configs:
        num_ctas = 2 if gluon_config.USE_TWO_CTA else 1
        epilogue_n, epilogue_stages = get_epilogue_subtile(
            gluon_config.BLOCK_M,
            gluon_config.BLOCK_N,
            gluon_config.USE_TMA_STORE,
            gluon_config.USE_TWO_CTA,
        )
        configs.append(
            Config(
                kwargs={
                    "BLOCK_M": gluon_config.BLOCK_M,
                    "BLOCK_N": gluon_config.BLOCK_N,
                    "BLOCK_K": gluon_config.BLOCK_K,
                    "NUM_LOAD_BUFFERS": gluon_config.NUM_LOAD_BUFFERS,
                    "NUM_ACC_BUFFERS": gluon_config.NUM_ACC_BUFFERS,
                    "NUM_STORE_WARPS": gluon_config.NUM_STORE_WARPS,
                    "GROUP_SIZE_N": gluon_config.GROUP_SIZE_N,
                    "USE_TMA_STORE": gluon_config.USE_TMA_STORE,
                    "USE_TWO_CTA": gluon_config.USE_TWO_CTA,
                    "EPILOGUE_N": epilogue_n,
                    "EPILOGUE_STAGES": epilogue_stages,
                    "NUM_PROGRAMS": get_num_sms() // num_ctas,
                },
                num_stages=1,  # Dummy value; NUM_LOAD_BUFFERS/NUM_ACC_BUFFERS drive pipelining instead.
                num_warps=gluon_config.NUM_STORE_WARPS,
                num_ctas=num_ctas,
            ),
        )

    return configs


gluon_grouped_mm_template = GluonTemplate(
    name="gluon_grouped_mm",
    grid=persistent_gluon_grouped_mm_grid,
    source=load_kernel_template("helper_assign_maybe_constexpr")
    + load_kernel_template("gluon_mm_grouped"),
)


triton_grouped_mm_template = TritonTemplate(
    name="grouped_mm",
    grid=persistent_grouped_mm_grid,
    source=load_kernel_template("helper_assign_maybe_constexpr")
    + load_kernel_template("triton_mm_grouped"),
)

triton_scaled_grouped_mm_template = TritonTemplate(
    name="scaled_grouped_mm",
    grid=persistent_grouped_mm_grid,
    source=load_kernel_template("helper_assign_maybe_constexpr")
    + load_kernel_template("triton_mm_grouped"),
)

cutedsl_grouped_mm_template = CuteDSLTemplate(
    name="grouped_gemm_cutedsl",
    source=load_kernel_template("cutedsl_mm_grouped"),
)

flydsl_grouped_mm_template = FlyDSLTemplate(
    name="grouped_gemm_flydsl",
    source=load_kernel_template("flydsl_grouped_mm"),
)


def use_flydsl_grouped_mm_template(
    mat_a: TensorBox,
    mat_b: TensorBox,
    layout: Layout,
    a_is_2d: bool,
    b_is_2d: bool,
    offs: TensorBox | None,
    bias: TensorBox | None,
    is_nonzero: bool,
    scaled: bool,
) -> bool:
    """Return whether grouped MM can use the FlyDSL gfx950 template."""
    if scaled:
        return False
    if not is_nonzero or not use_flydsl_gemm_template(layout):
        return False
    if not (a_is_2d and not b_is_2d and offs is not None):
        return False
    if bias is not None:
        return False
    if mat_a.get_dtype() != mat_b.get_dtype() or layout.dtype != mat_a.get_dtype():
        return False

    sizevars = V.graph.sizevars
    mat1_stride = mat_a.get_stride()
    mat2_stride = mat_b.get_stride()
    out_stride = layout.stride
    if not sizevars.statically_known_equals(mat1_stride[-1], 1):
        return False
    if not sizevars.statically_known_equals(out_stride[-1], 1):
        return False
    if not sizevars.statically_known_equals(mat2_stride[-1], 1):
        return False

    dtype = mat_a.get_dtype()
    if dtype not in (torch.float16, torch.bfloat16):
        return False

    n = mat_b.get_size()[-1]
    k = mat_a.get_size()[-1]
    g = mat_b.get_size()[0]
    if not sizevars.statically_known_equals(mat1_stride[-2], k):
        return False
    if not sizevars.statically_known_equals(mat2_stride[-2], n):
        return False
    if not sizevars.statically_known_equals(mat2_stride[-3], k * n):
        return False
    if not sizevars.statically_known_equals(out_stride[-2], n):
        return False

    itemsize = dtype.itemsize
    aligned_byte_offsets = (
        mat_a.get_layout().offset * itemsize,
        mat_b.get_layout().offset * itemsize,
    )
    if (
        is_unaligned(mat_a)
        or is_unaligned(mat_b)
        or any(
            not sizevars.statically_known_multiple_of(offset, GPU_ALIGN_BYTES)
            for offset in aligned_byte_offsets
        )
    ):
        return False

    m_static = PythonWrapperCodegen.statically_known_int_or_none(mat_a.get_size()[0])
    n_static = PythonWrapperCodegen.statically_known_int_or_none(n)
    k_static = PythonWrapperCodegen.statically_known_int_or_none(k)
    g_static = PythonWrapperCodegen.statically_known_int_or_none(g)
    if m_static is None or n_static is None or k_static is None or g_static is None:
        return False
    if n_static % 32 != 0 or k_static % 32 != 0:
        return False
    tensor_spans = (
        (m_static, k_static, k_static),
        (g_static, k_static * n_static, k_static * n_static),
        (m_static, n_static, n_static),
    )
    return all(
        _fits_int32_buffer_span(rows, stride, cols, itemsize)
        for rows, stride, cols in tensor_spans
    )


def get_flydsl_grouped_mm_template_kwargs(
    mat_a: TensorBox,
    mat_b: TensorBox,
) -> list[dict[str, object]]:
    """Return supported FlyDSL template configs for grouped matrix multiplication."""
    from ..heuristics.template.flydsl import (
        get_grouped_gemm_configs,
        is_grouped_gemm_config_valid_for_shape,
    )

    dtype = mat_a.get_dtype()
    n = mat_b.get_size()[-1]
    m_static = PythonWrapperCodegen.statically_known_int_or_none(mat_a.get_size()[0])
    n_static = PythonWrapperCodegen.statically_known_int_or_none(n)
    k_static = PythonWrapperCodegen.statically_known_int_or_none(mat_a.get_size()[-1])
    if m_static is None or n_static is None or k_static is None:
        return []

    from .vendored_templates.flydsl.kernels import GEMM_DTYPE_BF16, GEMM_DTYPE_FP16

    dtype_id = GEMM_DTYPE_FP16 if dtype == torch.float16 else GEMM_DTYPE_BF16
    num_xccs = flydsl_xcc_count(mat_a.get_device_or_error())
    return [
        {
            **gemm_config,
            "GEMM_DTYPE_ID": dtype_id,
            "GEMM_M": m_static,
            "GEMM_N": n_static,
            "GEMM_K": k_static,
            "NUM_XCCS": num_xccs,
        }
        for gemm_config in get_grouped_gemm_configs()
        if is_grouped_gemm_config_valid_for_shape(
            m_static, n_static, k_static, dtype_id, gemm_config
        )
    ]


def has_grouped_mm_triton_support(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    if torch.version.hip:
        # The grouped GEMM Triton template is supported on ROCm too. ATen
        # remains a separate autotune choice when fallback kernels are enabled.
        return True
    return torch.cuda.get_device_capability(device) >= (9, 0)


def _rocm_gcn_arch(device: torch.device | None) -> str:
    return torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]


def has_rocm_fp8_hardware_support(device: torch.device | None) -> bool:
    if not torch.version.hip:
        return False

    # Keep this in sync with torch.testing._internal.common_cuda.PLATFORM_SUPPORTS_FP8;
    # this is the production-side equivalent used to gate Triton FP8 lowering.
    arch = _rocm_gcn_arch(device)
    rocm_version_str = getattr(torch.version, "rocm", None) or torch.version.hip
    rocm_version = tuple(int(v) for v in rocm_version_str.split(".")[:2])
    if arch.startswith("gfx94"):
        return True
    if arch.startswith("gfx120") and rocm_version >= (6, 3):
        return True
    if arch.startswith("gfx95") and rocm_version >= (6, 5):
        return True
    return False


def has_scaled_grouped_mm_triton_support(mat_a: TensorBox, mat_b: TensorBox) -> bool:
    if not torch.version.hip:
        return True
    device = mat_a.get_device()
    if not has_rocm_fp8_hardware_support(device):
        return False

    arch = _rocm_gcn_arch(device)
    # Match ATen's ROCm rowwise scaled grouped GEMM contract: gfx94 uses the
    # FNUZ FP8 encoding, while newer FP8-capable arches use OCP FP8.
    expected_dtype = (
        torch.float8_e4m3fnuz if arch.startswith("gfx94") else torch.float8_e4m3fn
    )
    return mat_a.get_dtype() == expected_dtype and mat_b.get_dtype() == expected_dtype


def grouped_mm_args(
    mat1: TensorBox,
    mat2: TensorBox,
    offs: TensorBox | None,
    layout=None,
    out_dtype=None,
):
    mat1, mat2 = realize_inputs(mat1, mat2)
    if offs is not None:
        realize_inputs(offs)
    mat1_size = mat1.get_size()
    mat2_size = mat2.get_size()

    m1dim, m2dim = len(mat1_size), len(mat2_size)

    if m1dim not in (2, 3):
        raise AssertionError(f"Expected 2D or 3D mat1, got {m1dim}D")
    if m2dim not in (2, 3):
        raise AssertionError(f"Expected 2D or 3D mat2, got {m2dim}D")

    if layout is None:
        from torch._inductor.ir import FixedLayout

        if out_dtype is None:
            out_dtype = mat1.get_dtype()
        alignment = 16 // out_dtype.itemsize

        if m1dim == 2:
            if m2dim == 2:
                if offs is None:
                    raise AssertionError("offs must be provided for 2D x 2D grouped mm")
                out_size = [offs.get_size()[0], mat1_size[0], mat2_size[1]]
            else:
                out_size = [mat1_size[0], mat2_size[-1]]
        else:
            if m2dim == 2:
                out_size = [mat1_size[1], mat2_size[1]]
            else:
                out_size = [mat1_size[0], mat1_size[1], mat2_size[-1]]
        # Match the ATen extern output layout: CUDA pads grouped GEMM outputs for
        # TMA alignment, while the ROCm and XPU ATen paths return contiguous
        # tensors.
        # TODO: Revisit whether 16-byte alignment would be beneficial for gfx1250.
        if torch.version.hip or mat1.get_device().type == "xpu":
            if len(out_size) == 2:
                out_stride = [out_size[1], 1]
            else:
                out_stride = [out_size[1] * out_size[2], out_size[2], 1]
        else:
            size_padded = (out_size[-1] + alignment - 1) // alignment * alignment
            if len(out_size) == 2:
                out_stride = [size_padded, 1]
            else:
                out_stride = [out_size[1] * size_padded, size_padded, 1]

        layout = FixedLayout(
            mat1.get_device(),
            out_dtype,
            out_size,
            out_stride,
        )
    else:
        if out_dtype is not None:
            raise AssertionError("out_dtype is ignored if layout is specified.")

    return (mat1_size, mat2_size, layout, mat1, mat2, offs)


aten__grouped_mm = ExternKernelChoice(
    torch._grouped_mm,
    "at::_grouped_mm",
    op_overload=aten._grouped_mm.default,
    has_out_variant=False,
)


aten__scaled_grouped_mm = ExternKernelChoice(
    torch._scaled_grouped_mm,
    "at::_scaled_grouped_mm",
    op_overload=aten._scaled_grouped_mm.default,
    has_out_variant=False,
)


def can_use_triton_kernel(
    mat_a: TensorBox,
    mat_b: TensorBox,
    offs: TensorBox | None,
    bias: TensorBox | None,
    scale_result: TensorBox | None,
) -> bool:
    if not has_grouped_mm_triton_support(mat_a.get_device()):
        return False
    if not has_triton():
        return False

    # The _grouped_mm()/_scaled_grouped_mm() operator do not support
    # bias nor scale_result yet.
    if bias is not None:
        return False
    if scale_result is not None:
        return False

    if len(mat_a.get_size()) == 2 or len(mat_b.get_size()) == 2:
        return offs is not None
    else:
        return offs is None


def can_use_gluon_kernel(
    mat_a: TensorBox,
    mat_b: TensorBox,
    offs: TensorBox | None,
    bias: TensorBox | None,
    scale_result: TensorBox | None,
) -> bool:
    if bias is not None or scale_result is not None:
        return False

    if not torch.cuda.is_available() or torch.version.hip:
        return False

    device = mat_a.get_device()
    if device is None or device.type != "cuda":
        return False

    # Check for Blackwell GPU (SM 10.0 or 10.3)
    major, minor = torch.cuda.get_device_capability(device)
    if not (major == 10 and minor in [0, 3]):
        return False

    if not has_triton():
        return False

    try:
        from triton.experimental import gluon  # noqa: F401
    except ImportError:
        return False

    # FIXME: Reconsider rejecting dynamic shapes here, as CuTeDSL does.
    # We accept them to match Triton, but they cost performance: with
    # symbolic shapes autotuning cannot compare shape-dependent
    # configs, so it settles on a more conservative one.

    if len(mat_a.get_size()) == 2 or len(mat_b.get_size()) == 2:
        if offs is None:
            return False
    elif offs is not None:
        return False

    # tcgen05 computes fp32 as tf32, and reads such operands from shared memory
    # only K-major.
    a_is_k_major = mat_a.get_stride()[-1] == 1
    b_is_k_major = mat_b.get_stride()[-2] == 1
    allow_tf32 = torch.backends.cuda.matmul.fp32_precision == "tf32"
    if mat_a.get_dtype() == torch.float32 and not (
        allow_tf32 and a_is_k_major and b_is_k_major
    ):
        return False

    # Gluon descriptor shapes are int32, and it has no pointer-load fallback.
    a_size, b_size = mat_a.get_size(), mat_b.get_size()
    shapes = [a_size, b_size]
    # Ragged descriptors address at most 2**30 rows (triton/tools/ragged_tma.py),
    # i.e. 2 * rows - 1 has to fit in int32 too.
    if len(a_size) == 2 and len(b_size) == 3:
        shapes.append([2 * a_size[0] - 1])
    elif len(a_size) == 2 and not a_is_k_major and not b_is_k_major:
        shapes.append([2 * a_size[1] - 1])
    # AOTI does not check Inductor's guards at runtime.
    return _descriptor_shapes_fit_in_int32(shapes, add_guards=not V.graph.aot_mode)


def create_offsets(offs_box, m1_is_2d, m2_is_2d, m, n, k, alignment):
    if m1_is_2d:
        if m2_is_2d:
            end = k
        else:
            end = m
    else:
        if m2_is_2d:
            end = n
        else:
            return None

    end_hint = V.graph.sizevars.optimization_hint(end)
    noffs_hint = V.graph.sizevars.optimization_hint(offs_box.get_size()[0])
    offs = torch.arange(1, noffs_hint + 1, dtype=torch.float32) * (
        end_hint / noffs_hint
    )
    offs[:-1] = (offs[:-1] / alignment).round() * alignment
    offs = offs.clamp(max=end_hint)  # Ensure non-decreasing up to end_hint
    offs[-1] = end_hint
    return offs.to(dtype=offs_box.get_dtype(), device=offs_box.get_device())


def _tuned_grouped_mm_common(
    operator_name: str,
    algorithm_name: str,
    extern_kernel_choice: ExternKernelChoice,
    kernel_template: TritonTemplate,
    mat_a: TensorBox,
    mat_b: TensorBox,
    scale_a: TensorBox | None = None,
    scale_b: TensorBox | None = None,
    offs: TensorBox | None = None,
    bias: TensorBox | None = None,
    scale_result: TensorBox | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool | None = None,
    layout: Layout | None = None,
) -> TensorBox:
    if (scale_a is None) != (scale_b is None):
        raise AssertionError(
            "scale_a and scale_b must both be None or both be provided"
        )
    if scale_result is not None and scale_a is None:
        raise AssertionError("scale_result requires scale_a and scale_b")

    m1_size, m2_size, layout, mat_a, mat_b, offs = grouped_mm_args(
        mat_a, mat_b, offs, layout=layout, out_dtype=out_dtype
    )
    counters["aten_mm_info"][operator_name] += 1
    log_message = f"Tuned {operator_name}: mat1_shape=%s, mat2_shape=%s, mat1_dtype=%s, mat2_dtype=%s, output_layout=%s"
    log.info(
        log_message,
        m1_size,
        m2_size,
        mat_a.get_dtype(),
        mat_b.get_dtype(),
        layout,
    )

    if scale_a is not None and scale_b is not None:
        check_supported_striding(mat_a, mat_b)

    # workaround for Inductor not supporting optional tensor input arguments
    input_nodes: list[Any] = [mat_a, mat_b]
    if scale_a is not None:
        input_nodes.append(realize_inputs(scale_a))
    if scale_b is not None:
        input_nodes.append(realize_inputs(scale_b))
    if offs is not None:
        input_nodes.append(realize_inputs(offs))

    if use_fast_accum is None:
        aten_choice = extern_kernel_choice.bind(
            input_nodes,
            layout,
            out_dtype=out_dtype,
        )
    else:
        aten_choice = extern_kernel_choice.bind(
            input_nodes,
            layout,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
    if use_fast_accum is None:
        use_fast_accum = False

    choices: list[ChoiceCaller] = []
    # Native _grouped_mm accepts FP32 even though its current meta function is
    # narrower. Keep that path safe when the meta contract is corrected.
    if is_bf16x9_matmul(mat_a.get_device().type, mat_a.get_dtype()):
        # See Note [BF16x9 precision] in torch/_inductor/utils.py.
        choices.append(aten_choice)
        node, _ = autotune_select_algorithm(
            algorithm_name, choices, input_nodes, layout
        )
        return node
    if use_aten_gemm_kernels():
        choices.append(aten_choice)

    _, is_nonzero = _is_static_problem(layout)

    # Checking only for the equality of corresponding dims of
    # multiplicands here, relying on meta function checks for
    # everything else.
    if len(m1_size) == 2:
        if len(m2_size) == 2:
            m, k1 = m1_size
            k2, n = m2_size

            g = offs.get_size()[0]
            k = V.graph.sizevars.check_equals(k1, k2)
            a_is_2d, b_is_2d = True, True
        else:
            g1 = offs.layout.size[0]
            m, k1 = m1_size
            g2, k2, n = m2_size
            g = V.graph.sizevars.check_equals_and_simplify(g1, g2)
            k = V.graph.sizevars.check_equals(k1, k2)
            a_is_2d, b_is_2d = True, False
    else:
        if len(m2_size) == 2:
            g1 = offs.layout.size[0]
            g2, m, k1 = m1_size
            k2, n = m2_size
            g = V.graph.sizevars.check_equals_and_simplify(g1, g2)
            k = V.graph.sizevars.check_equals(k1, k2)
            a_is_2d, b_is_2d = False, True
        else:
            g1, m, k1 = m1_size
            g2, k2, n = m2_size
            g = V.graph.sizevars.check_equals_and_simplify(g1, g2)
            k = V.graph.sizevars.check_equals(k1, k2)
            a_is_2d, b_is_2d = False, False
    a_is_k_major = mat_a.get_stride()[-1] == 1
    b_is_k_major = mat_b.get_stride()[-2] == 1

    scaled = scale_a is not None

    gluon_mode = inductor_config.triton.gluon_mode
    use_gluon = (
        is_nonzero
        and gluon_mode is not None
        and not scaled
        and use_triton_template(layout)
        and can_use_gluon_kernel(mat_a, mat_b, offs, bias, scale_result)
    )

    if (
        is_nonzero
        and use_triton_template(layout)
        and not (use_gluon and gluon_mode == "force")
        and can_use_triton_kernel(mat_a, mat_b, offs, bias, scale_result)
        and (not scaled or has_scaled_grouped_mm_triton_support(mat_a, mat_b))
    ):
        triton_has_make_tensor_descriptor = hasattr(tl, "make_tensor_descriptor")
        triton_has_experimental_make_tensor_descriptor = hasattr(
            tl, "_experimental_make_tensor_descriptor"
        )
        use_tma_load = (
            (
                triton_has_make_tensor_descriptor
                or triton_has_experimental_make_tensor_descriptor
            )
            and _descriptor_shape_fits_in_int32(mat_a.get_size(), add_guards=True)
            and _descriptor_shape_fits_in_int32(mat_b.get_size(), add_guards=True)
            and _tma_descriptor_max_offset_fits_in_int32(mat_a, add_guards=True)
            and _tma_descriptor_max_offset_fits_in_int32(mat_b, add_guards=True)
        )
        kwargs = {
            "SCALED": scaled,
            "A_IS_2D": a_is_2d,
            "B_IS_2D": b_is_2d,
            "A_IS_K_MAJOR": a_is_k_major,
            "B_IS_K_MAJOR": b_is_k_major,
            "USE_FAST_ACCUM": use_fast_accum,
            "NUM_SMS": get_num_sms(),
            "USE_TMA_LOAD": use_tma_load,
            "USE_EXPERIMENTAL_MAKE_TENSOR_DESCRIPTOR": triton_has_experimental_make_tensor_descriptor,
        }

        for config in early_config_prune(
            g, m, mat_a.dtype.itemsize, grouped_mm_configs(), kwargs
        ):
            kernel_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=layout,
                num_stages=config.num_stages,
                num_warps=config.num_warps,
                **kwargs,
                **config.kwargs,
            )

    if use_blackwell_cutedsl_grouped_mm(
        mat_a, mat_b, layout, a_is_2d, b_is_2d, offs, bias, scale_result
    ):
        for config in get_groupgemm_configs():
            kwargs = dict(
                ACC_DTYPE="cutlass.Float32",
            )

            cutedsl_grouped_mm_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=layout,
                **kwargs,
                **asdict(config),
            )

    if use_flydsl_grouped_mm_template(
        mat_a,
        mat_b,
        layout,
        a_is_2d,
        b_is_2d,
        offs,
        bias,
        is_nonzero,
        scaled,
    ):
        for flydsl_kwargs in get_flydsl_grouped_mm_template_kwargs(mat_a, mat_b):
            flydsl_grouped_mm_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=layout,
                **flydsl_kwargs,
            )

    if (
        is_nonzero
        and a_is_2d
        and not b_is_2d
        and offs is not None
        and not scaled
        and use_nv_universal_gemm_template(layout, m, n, k, mat_a, mat_b, offs, g)
    ):
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm import (
            add_nv_universal_grouped_gemm_choices,
        )

        add_nv_universal_grouped_gemm_choices(
            choices,
            layout,
            input_nodes,
            accumulator_type=torch.float32,
        )

    if use_gluon:
        kwargs = {
            "A_IS_2D": a_is_2d,
            "B_IS_2D": b_is_2d,
            "A_IS_K_MAJOR": a_is_k_major,
            "B_IS_K_MAJOR": b_is_k_major,
        }
        # Both stores are autotuned, regardless of triton.enable_template_tma_store.
        # When N varies, a TMA store needs 16-byte aligned group offsets. Eager needs
        # them only for bf16, so don't add the requirement for other dtypes.
        n_is_varying = b_is_2d and not a_is_2d
        can_use_tma_store = (
            not n_is_varying or mat_a.get_dtype() == torch.bfloat16
        ) and can_use_tma(output_layout=layout, add_guards=True)
        # Lazy compile launches without a cluster.
        lazy_cpp_wrapper = (
            V.graph.cpp_wrapper
            and inductor_config.triton.autotune_at_compile_time is False
        )
        for config in gluon_grouped_mm_configs(
            mat_a.get_dtype(), g, m, n, k, a_is_2d, b_is_2d
        ):
            if config.kwargs["USE_TMA_STORE"] and not can_use_tma_store:
                continue
            if config.num_ctas > 1 and lazy_cpp_wrapper:
                continue
            gluon_grouped_mm_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=layout,
                num_stages=config.num_stages,
                num_warps=config.num_warps,
                num_ctas=config.num_ctas,
                **(kwargs | config.kwargs),
            )

    input_gen_fns = {}
    if offs is not None:
        input_offs_idx = 2 if scale_a is None else 4
        alignment = 16 // mat_a.dtype.itemsize
        input_gen_fns[input_offs_idx] = lambda x: create_offsets(
            x, a_is_2d, b_is_2d, m, n, k, alignment
        )
    node, _ = autotune_select_algorithm(
        algorithm_name, choices, input_nodes, layout, input_gen_fns=input_gen_fns
    )
    return node


@register_lowering(aten._grouped_mm.default, type_promotion_kind=None)
def tuned_grouped_mm(
    mat_a: TensorBox,
    mat_b: TensorBox,
    offs: TensorBox | None = None,
    bias: TensorBox | None = None,
    out_dtype: torch.dtype | None = None,
    layout: Layout | None = None,
) -> TensorBox:
    """Auto-tuning for _grouped_mm() operator."""

    return _tuned_grouped_mm_common(
        "aten._grouped_mm.default",
        "grouped_mm",
        aten__grouped_mm,
        triton_grouped_mm_template,
        mat_a,
        mat_b,
        None,
        None,
        offs,
        bias,
        None,
        out_dtype,
        None,
        layout,
    )


@register_lowering(aten._scaled_grouped_mm.default, type_promotion_kind=None)
def tuned_scaled_grouped_mm(
    mat_a: TensorBox,
    mat_b: TensorBox,
    scale_a: TensorBox,
    scale_b: TensorBox,
    offs: TensorBox | None = None,
    bias: TensorBox | None = None,
    scale_result: TensorBox | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    layout: Layout | None = None,
) -> TensorBox:
    """Auto-tuning for _scaled_grouped_mm() operator."""

    # matching _scaled_grouped_mm_cuda Blas.cpp implementation
    out_dtype = out_dtype or torch.bfloat16

    return _tuned_grouped_mm_common(
        "aten._scaled_grouped_mm.default",
        "scaled_grouped_mm",
        aten__scaled_grouped_mm,
        triton_scaled_grouped_mm_template,
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        offs,
        bias,
        scale_result,
        out_dtype,
        use_fast_accum,
        layout,
    )


def _flydsl_grouped_shape(
    mat_a: TensorBox, mat_b: TensorBox, offs: TensorBox
) -> tuple[int, int, int, int] | None:
    """(M hint, N, K, G) for a 2D-ragged x 3D grouped GEMM, or None.

    N, K and G are compile keys and must be static, and `offs` must name
    exactly the groups B stacks. M is only a size hint: the kernel reads total
    M from the output at launch and the group sizes from `offs` on device, so
    a dynamic token dim (the usual MoE case) is served, with the tile picked
    for the hint and reused for every M the graph sees.
    """
    g = mat_b.get_size()[0]
    k = mat_a.get_size()[-1]
    n = mat_b.get_size()[-1]
    statically_known = PythonWrapperCodegen.statically_known_int_or_none
    n_static = statically_known(n)
    k_static = statically_known(k)
    g_static = statically_known(g)
    if n_static is None or k_static is None or g_static is None:
        return None
    if not V.graph.sizevars.statically_known_equals(offs.get_size()[0], g):
        return None
    m_hint = V.graph.sizevars.optimization_hint(mat_a.get_size()[0])
    return m_hint, n_static, k_static, g_static


# FlyDSL packs operand shapes as int32 and the MXFP8 kernels pass 1-D views;
# mirrors _INT32_MAX in the vendored kernels, which import FlyDSL.
_FLYDSL_INT32_MAX = (1 << 31) - 1


flydsl_mxfp8_grouped_mm_template = FlyDSLTemplate(
    name="mxfp8_grouped_gemm_flydsl",
    source=load_kernel_template("flydsl_mxfp8_grouped_mm"),
)

flydsl_mxfp8_wgrad_template = FlyDSLTemplate(
    name="mxfp8_wgrad_flydsl",
    source=load_kernel_template("flydsl_mxfp8_wgrad"),
)


def get_flydsl_mxfp8_grouped_mm_template_kwargs(
    mat_a: TensorBox,
    mat_b: TensorBox,
    scale_a: TensorBox,
    scale_b: TensorBox,
    offs: TensorBox | None,
    layout: Layout,
    is_nonzero: bool,
) -> list[dict[str, object]]:
    """Return supported FlyDSL template configs for an MXFP8 grouped GEMM.

    The recipe/swizzle/bias/multi-level gates are checked by the caller; what
    is left here is the dtype, shape, stride and alignment contract of the
    kernel itself.
    """
    from ..heuristics.template.flydsl import (
        get_mxfp8_grouped_gemm_configs,
        is_mxfp8_grouped_gemm_config_valid_for_shape,
        MXFP8_SCALE_BLOCK,
    )

    if not is_nonzero or not use_flydsl_gemm_template(layout):
        return []
    if offs is None:
        return []
    # 2D ragged A gathered by group offsets against a 3D [G, K, N] B. The
    # kernel groups the output rows, which is exactly this case and no other.
    if len(mat_a.get_size()) != 2 or len(mat_b.get_size()) != 3:
        return []
    if mat_a.get_dtype() != torch.float8_e4m3fn:
        return []
    if mat_b.get_dtype() != torch.float8_e4m3fn:
        return []
    if layout.dtype != torch.bfloat16:
        return []
    if scale_a.get_dtype() != torch.float8_e8m0fnu:
        return []
    if scale_b.get_dtype() != torch.float8_e8m0fnu:
        return []
    if offs.get_dtype() != torch.int32:
        return []
    # The kernel unrolls one scalar offset load per group at trace time, so the
    # offsets tensor has to name exactly the groups B stacks.
    if len(offs.get_size()) != 1:
        return []

    sizevars = V.graph.sizevars
    g = mat_b.get_size()[0]
    k = mat_a.get_size()[-1]
    n = mat_b.get_size()[-1]
    shape = _flydsl_grouped_shape(mat_a, mat_b, offs)
    if shape is None:
        return []
    m_hint, n_static, k_static, g_static = shape

    if k_static % MXFP8_SCALE_BLOCK != 0:
        return []
    scale_k = k_static // MXFP8_SCALE_BLOCK

    mat_a_stride = mat_a.get_stride()
    mat_b_stride = mat_b.get_stride()
    scale_a_stride = scale_a.get_stride()
    scale_b_stride = scale_b.get_stride()
    out_stride = layout.stride

    # A is (M, K) row-major and its scales are (M, K // 32) row-major.
    if not sizevars.statically_known_equals(mat_a_stride[-1], 1):
        return []
    if not sizevars.statically_known_equals(mat_a_stride[-2], k):
        return []
    # B is presented as [G, K, N] but the kernel reads a stack of [N, K]
    # row-major weight planes, i.e. exactly the "mat_b is transposed" layout
    # every scaled GEMM already requires. Anything else would need a copy.
    if not sizevars.statically_known_equals(mat_b_stride[-2], 1):
        return []
    if not sizevars.statically_known_equals(mat_b_stride[-1], k):
        return []
    if not sizevars.statically_known_equals(mat_b_stride[0], k * n):
        return []
    if not sizevars.statically_known_equals(out_stride[-1], 1):
        return []
    if not sizevars.statically_known_equals(out_stride[-2], n):
        return []

    # Scales are the plain unswizzled MX layout the ROCm recipe asks for:
    # (M, K // 32) for A, and the op's flat per-group stack (G, N * K // 32)
    # for B, which is a [G, N, K // 32] plane per group.
    if len(scale_a.get_size()) != 2 or len(scale_b.get_size()) != 2:
        return []
    # One scale row per token row. With a dynamic token dim, dynamo gives A and
    # its scales separate symbols, so equality cannot always be proven here.
    # The template checks it at launch instead of guarding: a guard would be
    # dropped for unbacked sizes and frozen shape envs, and would outlive a
    # later decline.
    scale_rows, a_rows = scale_a.get_size()[0], mat_a.get_size()[0]
    if not sizevars.statically_known_equals(
        scale_rows, a_rows
    ) and sizevars.optimization_hint(scale_rows) != sizevars.optimization_hint(a_rows):
        return []
    if not sizevars.statically_known_equals(scale_a.get_size()[1], scale_k):
        return []
    if not sizevars.statically_known_equals(scale_a_stride[-1], 1):
        return []
    if not sizevars.statically_known_equals(scale_a_stride[-2], scale_k):
        return []
    if not sizevars.statically_known_equals(scale_b.get_size()[0], g):
        return []
    if not sizevars.statically_known_equals(scale_b.get_size()[1], n * scale_k):
        return []
    if not sizevars.statically_known_equals(scale_b_stride[-1], 1):
        return []
    if not sizevars.statically_known_equals(scale_b_stride[-2], n * scale_k):
        return []

    # Every operand is read through 16-byte buffer loads, so an operand that
    # starts mid-vector cannot be served. fp8 and e8m0 are both one byte, so
    # the element offset is the byte offset.
    operands = (mat_a, mat_b, scale_a, scale_b)
    if any(is_unaligned(node) for node in operands):
        return []
    if any(
        not sizevars.statically_known_multiple_of(
            node.get_layout().offset, GPU_ALIGN_BYTES
        )
        for node in operands
    ):
        return []

    # The kernel addresses every operand through a 32-bit buffer descriptor.
    # `_row_windows` splits the token dim so the M-dependent operands always
    # fit, but the weight and its scales are not split and must fit outright.
    # The tile is sized against the grid cap of the device the kernel launches on.
    num_cus = flydsl_device_properties(layout.device).multi_processor_count

    weight_spans = (
        (g_static, n_static * k_static, n_static * k_static),
        (g_static, n_static * scale_k, n_static * scale_k),
    )
    if any(
        not _fits_int32_buffer_span(rows, stride, cols, 1)
        for rows, stride, cols in weight_spans
    ):
        return []

    return [
        {
            **gemm_config,
            "GEMM_G": g_static,
            "GEMM_N": n_static,
            "GEMM_K": k_static,
        }
        for gemm_config in get_mxfp8_grouped_gemm_configs(
            m_hint, n_static, k_static, g_static, num_cus
        )
        if is_mxfp8_grouped_gemm_config_valid_for_shape(
            n_static, k_static, g_static, gemm_config
        )
    ]


def get_flydsl_mxfp8_wgrad_template_kwargs(
    mat_a: TensorBox,
    mat_b: TensorBox,
    scale_a: TensorBox,
    scale_b: TensorBox,
    offs: TensorBox | None,
    layout: Layout,
    is_nonzero: bool,
) -> list[dict[str, object]]:
    """FlyDSL config for the 2D x 2D (wgrad) form: groups split the contraction M.

    Group offsets must be multiples of 32 (the MX scale block); they are on the
    device, so the kernel checks them and traps on a violation, as MSLK asserts.
    """
    if not is_nonzero or not use_flydsl_gemm_template(layout) or offs is None:
        return []
    if len(mat_a.get_size()) != 2 or len(mat_b.get_size()) != 2:
        return []
    if mat_a.get_dtype() != torch.float8_e4m3fn:
        return []
    if mat_b.get_dtype() != torch.float8_e4m3fn:
        return []
    if layout.dtype != torch.bfloat16:
        return []
    if scale_a.get_dtype() != torch.float8_e8m0fnu:
        return []
    if scale_b.get_dtype() != torch.float8_e8m0fnu:
        return []
    if offs.get_dtype() != torch.int32 or len(offs.get_size()) != 1:
        return []
    sizevars = V.graph.sizevars
    # The kernel reads offs[i] at byte 4 * i, so the offsets must be dense.
    if not sizevars.statically_known_equals(offs.get_stride()[0], 1):
        return []

    statically_known = PythonWrapperCodegen.statically_known_int_or_none
    n = statically_known(mat_a.get_size()[0])
    k = statically_known(mat_b.get_size()[1])
    g = statically_known(offs.get_size()[0])
    if n is None or k is None or g is None:
        return []
    # M (the routed token count) is dynamic and may be a separate symbol per
    # operand. The kernel reads it at launch and the template checks that the
    # operands agree, so only the hints have to match here.
    m_a, m_b = mat_a.get_size()[1], mat_b.get_size()[0]
    m = sizevars.optimization_hint(m_a)
    if sizevars.optimization_hint(m_b) != m:
        return []
    if m <= 0 or m % 128 != 0 or n % 16 != 0 or k % 16 != 0:
        return []
    scale_m = m // 32

    def is_row_major(node: TensorBox) -> bool:
        size, stride = node.get_size(), node.get_stride()
        return sizevars.statically_known_equals(
            stride[0], size[1]
        ) and sizevars.statically_known_equals(stride[1], 1)

    # A is row-major [N, M]; B is [M, K] with M contiguous; scales row-major.
    if not is_row_major(mat_a):
        return []
    if not (
        sizevars.statically_known_equals(mat_b.get_stride()[0], 1)
        and sizevars.statically_known_equals(mat_b.get_stride()[1], m_b)
    ):
        return []
    for scale, rows in ((scale_a, n), (scale_b, k)):
        if len(scale.get_size()) != 2 or not is_row_major(scale):
            return []
        if statically_known(scale.get_size()[0]) != rows:
            return []
        if sizevars.optimization_hint(scale.get_size()[1]) != scale_m:
            return []
    if not sizevars.statically_known_list_equals(layout.stride, [n * k, k, 1]):
        return []

    operands = (mat_a, mat_b, scale_a, scale_b)
    if any(is_unaligned(node) for node in operands):
        return []
    if any(
        not sizevars.statically_known_multiple_of(
            node.get_layout().offset, GPU_ALIGN_BYTES
        )
        for node in operands
    ):
        return []
    # The launcher re-checks the M-dependent operands against the real M.
    if max(n * m, k * m, g * n * k) > _FLYDSL_INT32_MAX:
        return []

    # FlyDSLTemplate does not freeze its inputs; pin the strides checked above
    # exactly (a plain freeze could pad them).
    for node in operands:
        if isinstance(node.get_layout(), FlexibleLayout):
            node.freeze_layout_with_exact_strides(node.get_stride())

    num_xccs = flydsl_xcc_count(layout.device)
    return [{"GEMM_N": n, "GEMM_K": k, "GEMM_G": g, "NUM_XCCS": num_xccs}]


# The op takes recipes and swizzles as plain ints, and the pybind enums compare
# equal to neither ints nor freshly constructed instances of themselves, so the
# two the lowering can serve are pinned to their integer values here.
_MXFP8_SCALE_RECIPE = cast(int, ScalingType.BlockWise1x32.value)
_NO_SWIZZLE = cast(int, SwizzleType.NO_SWIZZLE.value)


# Inductor has no template or extern choice for most _scaled_grouped_mm_v2
# recipes; defer those to the eager op exactly as the absence of a lowering
# used to. add_to_fallback_set is False because this handler is invoked from
# the lowering below rather than registered as the op's global fallback.
scaled_grouped_mm_v2_fallback = fallback_handler(
    aten._scaled_grouped_mm_v2.default, add_to_fallback_set=False
)


@register_lowering(aten._scaled_grouped_mm_v2.default, type_promotion_kind=None)
def tuned_scaled_grouped_mm_v2(
    mat_a: TensorBox,
    mat_b: TensorBox,
    scale_a: list[Any],
    scale_recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[Any],
    scale_recipe_b: list[int],
    swizzle_b: list[int],
    offs: TensorBox | None = None,
    bias: TensorBox | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: list[int] | None = None,
    use_fast_accum: bool = False,
    layout: Layout | None = None,
) -> TensorBox:
    """Auto-tuning for the _scaled_grouped_mm_v2() operator.

    Only one combination has a lowering here: MXFP8 x MXFP8 (BlockWise1x32
    e8m0 scales, NO_SWIZZLE) on gfx950, served by the vendored FlyDSL ragged
    grouped GEMM and wgrad. That combination has no ATen kernel on ROCm at all -- the
    MSLK grouped path is CUDA-only and `_mx8_mx8_bf16_grouped_mm_mslk` raises
    NOT_IMPLEMENTED there -- so the FlyDSL template is not competing with an
    extern choice, it is the only one, and no ATen choice is offered for it.
    Everything else falls back to the eager op, which is what happened before
    this lowering existed.
    """

    def _is_mxfp8_recipe(recipe: list[int]) -> bool:
        return len(recipe) == 1 and int(recipe[0]) == _MXFP8_SCALE_RECIPE

    is_single_level_scale = len(scale_a) == 1 and len(scale_b) == 1
    is_mxfp8 = (
        is_single_level_scale
        and _is_mxfp8_recipe(scale_recipe_a)
        and _is_mxfp8_recipe(scale_recipe_b)
        # An empty swizzle list is how F.scaled_grouped_mm spells "none".
        and not any(int(s) != _NO_SWIZZLE for s in swizzle_a)
        and not any(int(s) != _NO_SWIZZLE for s in swizzle_b)
        and bias is None
        # contraction_dim overrides which dim is K; the kernel only implements
        # the default (A dim 1, B dim 1 of a [G, K, N] operand).
        and not contraction_dim
    )

    if is_mxfp8 and offs is not None:
        m1_size, m2_size, mm_layout, mat_a, mat_b, offs = grouped_mm_args(
            mat_a, mat_b, offs, layout=layout, out_dtype=out_dtype or torch.bfloat16
        )
        _, is_nonzero = _is_static_problem(mm_layout)
        scale_a_real, scale_b_real = realize_inputs(scale_a[0], scale_b[0])
        offs_real = realize_inputs(offs)
        input_nodes: list[Any] = [
            mat_a,
            mat_b,
            scale_a_real,
            scale_b_real,
            offs_real,
        ]

        choices: list[ChoiceCaller] = []
        for flydsl_kwargs in get_flydsl_mxfp8_grouped_mm_template_kwargs(
            mat_a,
            mat_b,
            scale_a_real,
            scale_b_real,
            offs_real,
            mm_layout,
            is_nonzero,
        ):
            flydsl_mxfp8_grouped_mm_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=mm_layout,
                **flydsl_kwargs,
            )
        for flydsl_kwargs in get_flydsl_mxfp8_wgrad_template_kwargs(
            mat_a,
            mat_b,
            scale_a_real,
            scale_b_real,
            offs_real,
            mm_layout,
            is_nonzero,
        ):
            flydsl_mxfp8_wgrad_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=mm_layout,
                **flydsl_kwargs,
            )

        if choices:
            counters["aten_mm_info"]["aten._scaled_grouped_mm_v2.default"] += 1
            log.info(
                "Tuned aten._scaled_grouped_mm_v2.default: mat1_shape=%s, "
                "mat2_shape=%s, mat1_dtype=%s, mat2_dtype=%s, output_layout=%s",
                m1_size,
                m2_size,
                mat_a.get_dtype(),
                mat_b.get_dtype(),
                mm_layout,
            )
            m, k = m1_size
            n = m2_size[-1]
            alignment = 32 if len(m2_size) == 2 else 16 // mat_a.dtype.itemsize
            input_gen_fns = {
                4: lambda x: create_offsets(
                    x, True, len(m2_size) == 2, m, n, k, alignment
                )
            }
            node, _ = autotune_select_algorithm(
                "scaled_grouped_mm_v2",
                choices,
                input_nodes,
                mm_layout,
                input_gen_fns=input_gen_fns,
            )
            return node

    # contraction_dim is a non-optional int[] in the schema (default []); this
    # lowering defaults it to None, so coerce before the eager call.
    return scaled_grouped_mm_v2_fallback(
        mat_a,
        mat_b,
        scale_a,
        scale_recipe_a,
        swizzle_a,
        scale_b,
        scale_recipe_b,
        swizzle_b,
        offs,
        bias,
        out_dtype,
        [] if contraction_dim is None else contraction_dim,
        use_fast_accum,
    )
