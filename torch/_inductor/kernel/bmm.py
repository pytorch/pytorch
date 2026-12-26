# mypy: allow-untyped-defs
import dataclasses
import itertools
import logging
from typing import TYPE_CHECKING

import torch
from torch._decomp.decompositions import _gemm_skipped_at_alpha_zero
from torch._dynamo.utils import counters
from torch._inductor.codegen.rocm.ck_universal_gemm_template import CKGemmTemplate
from torch._inductor.kernel.mm_common import load_kernel_template

from .. import config as inductor_config, ir, lowering as L
from ..kernel_inputs import MMKernelInputs
from ..lowering import lowerings, make_pointwise, make_reduction, transform_args
from ..runtime.runtime_utils import get_max_y_grid
from ..select_algorithm import (
    autotune_select_algorithm,
    ExternKernelChoice,
    realize_inputs,
    SymbolicGridFn,
    TritonTemplate,
)
from ..utils import (
    _use_cutlass_for_op,
    is_bf16x9_matmul,
    use_aten_gemm_kernels,
    use_ck_gemm_template,
    use_cpp_bmm_template,
    use_cutlass_template,
    use_nv_universal_gemm_template,
    use_triton_template,
    use_triton_xpu_bmm_template,
)
from ..virtualized import ops, V
from .mm_common import (
    _is_static_problem,
    acc_type,
    is_batch_stride_largest_or_zero,
    mm_args,
    use_native_matmul,
    zero_addmm_input,
)


if TYPE_CHECKING:
    from ..ir import ChoiceCaller
    from ..select_algorithm import KernelTemplate

log = logging.getLogger(__name__)
aten = torch.ops.aten
prims = torch.ops.prims


@SymbolicGridFn
def bmm_grid(b, m, n, meta, *, cdiv, max):
    tiles = cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"])
    # Split batch across grid_y and grid_z to avoid exceeding CUDA grid_y limit.
    # When b <= max_y_grid, grid_z = 1 and behavior is identical to the original.
    max_y_grid = get_max_y_grid()
    grid_z = max(cdiv(b, max_y_grid), 1)
    grid_y = cdiv(b, grid_z)
    return (tiles, grid_y, grid_z)


@SymbolicGridFn
def bmm_shared_a_grid(b, m, n, meta, *, cdiv, max):
    tiles = cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"])
    return (tiles, cdiv(b, meta["BLOCK_Q"]), 1)


# We define each template kernel in a separate file which is the name of the input to load_kernel_template
# (e.g. triton_bmm for templates/triton_bmm.py.jinja).
# If you are adding a new template, please follow that pattern and add a new file with your implementation in the templates folder.
bmm_template = TritonTemplate(
    name="bmm",
    grid=bmm_grid,
    source=load_kernel_template("triton_bmm"),
    cache_codegen_enabled_for_template=True,
)

# Specialisation for a left operand shared across the batch, i.e. an expanded A
# whose batch stride is zero. The stock template re-fetches the same A tile once
# per batch; this one reuses it across BLOCK_Q batches. See the jinja source.
bmm_shared_a_template = TritonTemplate(
    name="bmm_shared_a",
    grid=bmm_shared_a_grid,
    source=load_kernel_template("triton_bmm_shared_a"),
)


def _use_bmm_shared_a(mat1, mat2, layout) -> bool:
    """Whether A is one matrix broadcast over the batch.

    Only worth it when there are enough batches to group: with a handful of
    batches the grouping just costs parallelism.
    """
    if not inductor_config.bmm_shared_a:
        return False
    sizevars = V.graph.sizevars
    if not sizevars.statically_known_equals(mat1.get_stride()[0], 0):
        return False
    # Batch size only gates profitability, so a hint is enough: requiring it to
    # be statically known would silently skip every model compiled with a
    # dynamic batch, which is most of them.
    batch_hint = sizevars.optimization_hint(mat2.get_size()[0], fallback=1)
    if batch_hint < 64:
        log.info("bmm_shared_a: declined, batch hint %s < 64", batch_hint)
        return False
    return True


def _bmm_shared_a_configs(dtype, allow_tf32):
    """Hand-tuned config space for the shared-A template.

    BLOCK_Q batches share one A tile and are laid side by side in the dot, so
    BLOCK_N * BLOCK_Q is the real dot width and the accumulator is
    BLOCK_M x BLOCK_N x BLOCK_Q floats; the bound below keeps that in registers.
    """
    acc = acc_type(dtype)

    for block_m, block_n, block_k, block_q, warps, stages in itertools.product(
        (64, 128), (32, 64), (32, 64), (2, 4, 8), (4, 8), (1, 2, 3)
    ):
        if not 64 <= block_n * block_q <= 256:
            continue
        if block_m * block_n * block_q > 64 * 256:
            continue
        yield {
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "BLOCK_K": block_k,
            "BLOCK_Q": block_q,
            "GROUP_M": 8,
            "ACC_TYPE": acc,
            "ALLOW_TF32": allow_tf32,
            "num_stages": stages,
            "num_warps": warps,
        }


@SymbolicGridFn
def blackwell_bmm_grid(*args, cdiv, max, min):
    # The BMM template supports both [B, M, N] and flattened [B * M, N]
    # outputs.  Read the logical problem from its compile-time mapping instead
    # of inferring it from the output layout passed before ``meta``.
    # Flatten logical batches and matrix tiles into one global persistent queue.
    meta = args[-1]
    b = meta["BATCH_SIZE"]
    m = meta["LOGICAL_M"]
    n = meta["LOGICAL_N"]
    grid_m = cdiv(m, meta["BLOCK_M"])
    if meta["TWO_CTAS"]:
        grid_m = cdiv(grid_m, 2) * 2
    tiles = b * grid_m * cdiv(n, meta["BLOCK_N"])
    # Under 2CTA both tiles and NUM_SMS are even, so every CTA has a partner.
    # The kernel strides by NUM_SMS, so the grid must not round it further.
    grid_x = min(meta["NUM_SMS"], tiles)
    return (grid_x, 1, 1)


blackwell_ws_persistent_tma_bmm_template = TritonTemplate(
    name="blackwell_bmm",
    grid=blackwell_bmm_grid,
    source=load_kernel_template("triton_blackwell_ws_persistent_tma_bmm")
    + load_kernel_template("triton_gemm_helpers"),
    cache_codegen_enabled_for_template=True,
)


@SymbolicGridFn
def persistent_bmm_grid(b, m, n, meta, *, cdiv, min):
    tiles = b * cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"])
    return (min(meta["NUM_SMS"], tiles), 1, 1)


# Intel XPU persistent bmm over per-batch rank-2 descriptors (see the jinja source).
xpu_persistent_bmm_template = TritonTemplate(
    name="bmm_xpu_persistent",
    grid=persistent_bmm_grid,
    source=load_kernel_template("triton_xpu_persistent_bmm"),
)

# Same source as the persistent template; NUM_SMS makes each tile its own work-group.
xpu_non_persistent_bmm_template = TritonTemplate(
    name="bmm_xpu_non_persistent",
    grid=persistent_bmm_grid,
    source=load_kernel_template("triton_xpu_persistent_bmm"),
)


@dataclasses.dataclass(frozen=True)
class BlackwellBMMConfig:
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_warps: int
    epilogue_subtile: int = 1
    data_partition_factor: int = 1
    separate_epilogue_store: bool = True
    two_ctas: bool = False


def is_blackwell_bmm_2cta_compatible(
    *,
    output_batch_rows: int,
    block_m: int,
    flatten_output: bool,
    tma_store: bool,
) -> bool:
    """Whether the current paired-CTA output contract is safe.

    The 2CTA template pairs adjacent M tiles. A flattened rank-2 output is safe
    only when every physical batch contains complete CTA pairs; otherwise the
    padded tile aliases the following batch. A rank-3 TMA output keeps the batch
    boundary explicit and safely suppresses the padded partner tile.
    """
    return (
        output_batch_rows > 1
        and tma_store
        and (not flatten_output or output_batch_rows % (2 * block_m) == 0)
    )


BLACKWELL_BMM_MAX_AUTOTUNE_CONFIGS = (
    BlackwellBMMConfig(64, 64, 128, 5, 4),
    BlackwellBMMConfig(128, 128, 128, 3, 8),
    BlackwellBMMConfig(128, 256, 64, 4, 8),
)


aten_bmm = ExternKernelChoice(torch.bmm, "at::bmm_out", op_overload=aten.bmm.out)
aten_bmm_dtype = ExternKernelChoice(
    torch.bmm,
    "at::bmm_dtype_out",
    name="bmm_dtype",
    op_overload=aten.bmm.dtype_out,
)
aten_baddbmm = ExternKernelChoice(
    torch.baddbmm, "at::baddbmm_out", op_overload=aten.baddbmm.out
)
aten_baddbmm_dtype = ExternKernelChoice(
    torch.baddbmm,
    "at::baddbmm_dtype_out",
    name="baddbmm_dtype",
    op_overload=aten.baddbmm.dtype_out,
)

# This path targets vmapped dot products and similar tiny vector contractions,
# where extern bmm launch overhead and lost fusion dominate. Keep the threshold
# conservative so reductions proven to be larger than the threshold continue
# through the normal bmm machinery.
_BMM_DOT_K_DECOMPOSE_THRESHOLD = 32
_BMM_DOT_DECOMPOSE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@L.register_lowering(aten.bmm)
def tuned_bmm(mat1, mat2, out_dtype=None, *, layout=None):
    """
    Lowering for autotuning aten.bmm with different backends (Aten, Triton, CUTLASS, etc.)
    """
    sizevars = V.graph.sizevars
    dtype = mat1.get_dtype()
    device_type = mat1.get_device().type
    use_bf16x9 = is_bf16x9_matmul(device_type, dtype)

    def dim_is_one_or_hint(dim):
        # The mul+sum decomposition is valid for any M/N. The size-1 hint is
        # only a profitability signal, so avoid specializing dynamic dims here.
        return sizevars.optimization_hint(dim, fallback=2) == 1

    def dim_is_not_known_gt(dim, threshold):
        # Do not use optimization_hint() for K: the same symbolic FX graph can
        # be code-cache reused across different concrete K values.
        return not sizevars.statically_known_gt(dim, threshold)

    if (
        not use_bf16x9
        and out_dtype is None
        and device_type in ("cuda", "xpu")
        and device_type == mat2.get_device().type
        and dtype == mat2.get_dtype()
        and dtype in _BMM_DOT_DECOMPOSE_DTYPES
        and dim_is_one_or_hint(mat1.get_size()[1])
        and dim_is_one_or_hint(mat2.get_size()[2])
        and dim_is_not_known_gt(mat1.get_size()[2], _BMM_DOT_K_DECOMPOSE_THRESHOLD)
    ):
        # Preserve dot-shaped bmm as pointwise/reduction IR so surrounding
        # operations can fuse instead of dispatching a tiny extern bmm.
        mat1 = L.unsqueeze(mat1, -1)
        mat2 = L.unsqueeze(mat2, 1)
        return L.sum_(L.mul(mat1, mat2), axis=2)

    if all(x.get_device().type == "cpu" for x in [mat1, mat2]):
        # decompose to small ops when memory bound
        if mat1.get_size()[1] == 1 or mat2.get_size()[2] == 1:
            if out_dtype is not None:
                # Multiply in out_dtype: bf16 products are exact in fp32, rounded in bf16.
                mat1 = L.to_dtype(mat1, out_dtype)
                mat2 = L.to_dtype(mat2, out_dtype)
            mat1 = L.unsqueeze(mat1, -1)
            mat2 = L.unsqueeze(mat2, 1)
            # L.sum_ promotes integers to int64 (mirroring torch.sum), but
            # aten.bmm promises the input dtype (or out_dtype when one is
            # given), so cast back to whichever the op promised.
            return L.to_dtype(L.sum_(L.mul(mat1, mat2), axis=2), out_dtype or dtype)

        def is_valid_to_require_contiguous(t):
            if not ir.is_storage_and_layout(t):
                return True
            _, layout = ir.as_storage_and_layout(t, freeze=False)
            return isinstance(layout, ir.FlexibleLayout)

        def is_preferred_layout_as_bmm_input(sizes, strides):
            # contiguous on one of the last two dims
            return (
                strides[-1] == 1 and (sizes[-2] == 1 or strides[-2] >= sizes[-1])
            ) or (strides[-2] == 1 and (sizes[-1] == 1 or strides[-1] >= sizes[-2]))

        # Make the input of bmm contiguous
        # if it is not contiguous on either of the last two dims,
        # because bmm cpu implementation would do contiguous() if not.
        # This is to avoid additional copies in bmm.
        def may_require_contiguous(t, meta_t):
            sizes = meta_t.meta["val"].size()
            strides = meta_t.meta["val"].stride()
            if not is_preferred_layout_as_bmm_input(sizes, strides):
                t = ir.ExternKernel.require_contiguous(t)
            return t

        # Only a bmm node holds mat1 and mat2 in args[0] and args[1].
        target = getattr(V.graph.current_node, "target", None)
        is_bmm_node = (
            isinstance(target, torch._ops.OpOverload)
            and target.overloadpacket is aten.bmm
        )
        if is_bmm_node and is_valid_to_require_contiguous(mat1):
            meta_mat1 = V.graph.current_node.args[0]
            mat1 = may_require_contiguous(mat1, meta_mat1)
        if is_bmm_node and is_valid_to_require_contiguous(mat2):
            meta_mat2 = V.graph.current_node.args[1]
            mat2 = may_require_contiguous(mat2, meta_mat2)

    if use_native_matmul(mat1, mat2):
        mat1 = lowerings[aten.unsqueeze](mat1, -1)
        mat2 = lowerings[aten.unsqueeze](mat2, 1)
        args, kwargs = transform_args(
            args=[mat1, mat2],
            kwargs={},
            broadcast=True,
            type_promotion_kind=None,
            convert_input_to_bool=False,
        )  # Handles broadcasting the arguments

        if inductor_config.triton.codegen_upcast_to_fp32 and mat1.dtype in [
            torch.float16,
            torch.bfloat16,
        ]:

            def _to_dtype(x):
                return ops.to_dtype(x, mat1.dtype, use_compute_types=False)

            args = [make_pointwise(_to_dtype)(x) for x in args]

        mul_pointwise = make_pointwise(ops.dot)(*args)
        # Else bmm(x_bf16, y_bf16, out_dtype=torch.float32) would return bf16.
        dot_reduction = make_reduction("dot", override_return_dtype=out_dtype)(
            mul_pointwise, 2
        )

        return dot_reduction

    # TODO(coconutruben): integrate into MMKernelInputs when all callsites use that
    m, n, k, layout, mat1, mat2 = mm_args(
        mat1, mat2, layout=layout, out_dtype=out_dtype
    )
    name = "bmm"

    # Create MMKernelInputs for BMM at the top
    kernel_inputs = MMKernelInputs([mat1, mat2], out_dtype=out_dtype)

    # below is for getting an overview logging info of inductor mms
    batch_size = mat1.get_size()[0]  # Extract batch dimension
    counters["aten_mm_info"][f"aten.bmm_{batch_size}_{m}_{n}_{k}"] += 1
    log.info(
        "Tuned aten.bmm: batch=%s, m=%s, n=%s, k=%s, mat1_dtype=%s, mat2_dtype=%s, output_layout=%s",
        batch_size,
        m,
        n,
        k,
        mat1.get_dtype(),
        mat2.get_dtype(),
        layout,
    )

    aten_handler: ExternKernelChoice = aten_bmm
    aten_extra_kwargs = {}
    if out_dtype:
        if mat1.get_device().type not in ("cpu", "cuda", "xpu"):
            raise AssertionError("out_dtype is only supported for CPU, CUDA or XPU")
        aten_handler = aten_bmm_dtype
        aten_extra_kwargs = {"out_dtype": out_dtype}

    choices: list[ChoiceCaller] = []
    if use_bf16x9:
        # See Note [BF16x9 precision] in torch/_inductor/utils.py.
        choices.extend(
            V.choices.get_template_configs(
                kernel_inputs,
                [aten_handler],
                name,
                kwarg_overrides={aten_handler.uid: aten_extra_kwargs},
            )
        )
        node, _ = autotune_select_algorithm(
            name, choices, kernel_inputs.nodes(), layout
        )
        return node

    # Collect all templates for unified call
    templates_to_use: list[ExternKernelChoice | KernelTemplate] = []
    kwarg_overrides = {}

    if use_aten_gemm_kernels():
        templates_to_use.append(aten_handler)
        kwarg_overrides[aten_handler.uid] = aten_extra_kwargs

    if use_triton_template(layout, check_max_autotune=False):
        templates_to_use.append(bmm_template)
        if (
            inductor_config.max_autotune or inductor_config.max_autotune_gemm
        ) and use_triton_xpu_bmm_template(mat1, mat2, layout=layout):
            templates_to_use.append(xpu_persistent_bmm_template)
            templates_to_use.append(xpu_non_persistent_bmm_template)

    # Single unified call for all templates
    choices.extend(
        V.choices.get_template_configs(
            kernel_inputs,
            templates_to_use,
            name,
            kwarg_overrides=kwarg_overrides,
        )
    )

    # TODO: enable the templates below for out_dtype once each has out_dtype coverage;
    # tuned_mm skips them the same way.

    # The shared-A specialisation carries an extra BLOCK_Q dimension that the
    # shared mm config heuristics do not know about, so its choices are added
    # directly here. They autotune against aten and the stock template as usual.
    if (
        out_dtype is None
        and use_triton_template(layout, check_max_autotune=False)
        and _use_bmm_shared_a(mat1, mat2, layout)
    ):
        log.info(
            "bmm_shared_a: offering specialised choices for bmm batch=%s m=%s n=%s k=%s",
            mat2.get_size()[0],
            m,
            n,
            k,
        )
        # Imported here: the heuristics package imports this module's templates.
        from ..heuristics.template.triton import mm_allow_tf32

        allow_tf32 = mm_allow_tf32(
            m, n, k, mat1.get_device(), mat1.get_dtype(), batched=True
        )
        for config in _bmm_shared_a_configs(mat1.get_dtype(), allow_tf32):
            bmm_shared_a_template.maybe_append_choice(
                choices,
                input_nodes=(mat1, mat2),
                layout=layout,
                **config,
            )
    _, is_nonzero = _is_static_problem(layout)
    batch_stride_largest_or_zero = is_batch_stride_largest_or_zero(mat1, mat2, layout)
    if (
        out_dtype is None
        and batch_stride_largest_or_zero
        and is_nonzero
        and use_cutlass_template(layout, m, n, k)
        and _use_cutlass_for_op(name)
    ):
        from ..codegen.cutlass.gemm_template import CUTLASS3xGemmTemplate

        CUTLASS3xGemmTemplate.add_cutlass_gemm_choices(
            choices, layout, kernel_inputs.nodes()
        )  # type: ignore[arg-type]

    if out_dtype is None and use_cpp_bmm_template(layout, mat1, mat2):
        from ..codegen.cpp_bmm_template import CppBmmTemplate

        CppBmmTemplate.add_choices(
            choices,
            layout,
            kernel_inputs.nodes(),
        )

    if out_dtype is None and use_ck_gemm_template(layout, m, n, k):
        CKGemmTemplate.add_ck_gemm_choices(choices, layout, kernel_inputs.nodes())

    if (
        out_dtype is None
        and is_nonzero
        and use_nv_universal_gemm_template(layout, m, n, k, mat1, mat2)
    ):
        from ..codegen.nv_universal_gemm import add_nv_universal_gemm_choices

        add_nv_universal_gemm_choices(choices, layout, kernel_inputs)

    node, _ = autotune_select_algorithm(name, choices, kernel_inputs.nodes(), layout)
    return node


# tuned_baddbmm_dtype lowers aten.baddbmm.dtype.
@L.register_lowering([aten.baddbmm.default, aten.baddbmm.out])
def tuned_baddbmm(inp, mat1, mat2, *, alpha=1, beta=1, layout=None):
    """
    Lowering for autotuning aten.mm with different backends (Aten, Triton, CUTLASS, etc.)
    """
    use_bf16x9 = is_bf16x9_matmul(mat1.get_device().type, mat1.get_dtype())
    template_inp = inp
    if not use_bf16x9 and beta == 0:
        template_inp = zero_addmm_input(inp, mat1, mat2)

    if use_native_matmul(mat1, mat2):
        if alpha == 0:
            # Skip mat1 @ mat2 but keep its [B, M, N] shape: inp may broadcast.
            product = lowerings[aten.full](
                [*mat1.get_size()[:2], mat2.get_size()[2]],
                0,
                dtype=mat1.get_dtype(),
                device=mat1.get_device(),
            )
        else:
            product = lowerings[aten.bmm](mat1, mat2)
            if alpha != 1:
                product = lowerings[aten.mul](alpha, product)
        if beta == 0:
            return product
        if beta != 1:
            inp = lowerings[aten.mul](beta, inp)
        return lowerings[aten.add](inp, product)

    # TODO(coconutruben): integrate into MMKernelInputs when all callsites use that
    m, n, k, layout, mat1, mat2, inp = mm_args(mat1, mat2, inp, layout=layout)

    # Create MMKernelInputs for BadDBMM at the top
    kernel_inputs = MMKernelInputs(
        [inp, mat1, mat2], scalars=dict(alpha=alpha, beta=beta)
    )

    # below is for getting an overview logging info of inductor mms
    batch_size = mat1.get_size()[0]
    counters["aten_mm_info"][f"aten.baddbmm_{batch_size}_{m}_{n}_{k}"] += 1
    log.info(
        "Tuned aten.baddbmm: batch_size=%s, m=%s, n=%s, k=%s, mat1_dtype=%s, mat2_dtype=%s, inp=%s, output_layout=%s",
        batch_size,
        m,
        n,
        k,
        mat1.get_dtype(),
        mat2.get_dtype(),
        inp.get_dtype(),
        layout,
    )
    name = "baddbmm"
    # options to tune from
    choices: list[ChoiceCaller] = []
    if use_bf16x9:
        # See Note [BF16x9 precision] in torch/_inductor/utils.py.
        choices.extend(
            V.choices.get_template_configs(
                kernel_inputs,
                [aten_baddbmm],
                name,
            )
        )
        node, _ = autotune_select_algorithm(
            name, choices, kernel_inputs.nodes(), layout
        )
        return node

    # Collect all templates for unified call
    templates_to_use: list[ExternKernelChoice | KernelTemplate] = []
    if use_aten_gemm_kernels():
        templates_to_use.append(aten_baddbmm)

    if use_triton_template(layout, check_max_autotune=False):
        templates_to_use.append(bmm_template)
        if (
            inductor_config.max_autotune or inductor_config.max_autotune_gemm
        ) and use_triton_xpu_bmm_template(mat1, mat2, layout=layout):
            templates_to_use.append(xpu_persistent_bmm_template)
            templates_to_use.append(xpu_non_persistent_bmm_template)
        if beta == 0:
            # bmm_template reads inp, and autotuning benchmarks every baddbmm
            # choice on the same inputs, so ATen gets the zeros too.
            *_, inp = mm_args(mat1, mat2, template_inp, layout=layout)
            kernel_inputs = MMKernelInputs(
                [inp, mat1, mat2], scalars=dict(alpha=alpha, beta=beta)
            )

    # Single unified call for all templates
    choices.extend(
        V.choices.get_template_configs(kernel_inputs, templates_to_use, name)
    )

    node, _ = autotune_select_algorithm(name, choices, kernel_inputs.nodes(), layout)
    return node


@L.register_lowering(aten.baddbmm.dtype, type_promotion_kind=None)
def tuned_baddbmm_dtype(inp, mat1, mat2, out_dtype, *, alpha=1, beta=1, layout=None):
    """Lowering for ``aten.baddbmm.dtype``, e.g. bf16 batches accumulated into fp32.

    ``type_promotion_kind=None`` keeps the batches bf16: default promotion with an
    fp32 ``inp`` would upcast them and run an fp32 GEMM.

        out_dtype == batch dtype  plain baddbmm (``tuned_baddbmm``)
        cpp_wrapper or AOTI       bmm.dtype, then one pointwise kernel
        otherwise                 at::baddbmm_dtype_out only, also under max-autotune
    """
    device_type = mat1.get_device().type
    torch._check(
        device_type in ("cpu", "cuda", "xpu"),
        lambda: f"out_dtype is only supported for CPU, CUDA or XPU, but got {device_type}",
    )

    # Same dtype: run plain baddbmm to match eager (see `baddbmm_dtype`).
    if out_dtype == mat1.get_dtype():
        return lowerings[aten.baddbmm.default](
            inp, mat1, mat2, alpha=alpha, beta=beta, layout=layout
        )

    # TODO: drop the cpp_wrapper fallback once aten.baddbmm.dtype_out has an
    # AOTI C shim (torchgen/aoti/fallback_ops.py).
    if V.graph.cpp_wrapper:
        # Skip the GEMM where eager does: inf and NaN in the batches don't propagate.
        if _gemm_skipped_at_alpha_zero(alpha, mat1.get_device()):
            result = lowerings[aten.full](
                [*mat1.get_size()[:2], mat2.get_size()[2]],
                0,
                dtype=out_dtype,
                device=mat1.get_device(),
            )
        else:
            result = lowerings[aten.bmm](mat1, mat2, out_dtype, layout=layout)
            if alpha != 1:
                result = lowerings[aten.mul](alpha, result)

        # beta == 0 ignores inp, NaN and inf included.
        if beta == 0:
            return result

        inp = lowerings[prims.convert_element_type](inp, out_dtype)
        if beta != 1:
            inp = lowerings[aten.mul](beta, inp)
        return lowerings[aten.add](result, inp)

    m, n, k, layout, mat1, mat2 = mm_args(
        mat1, mat2, layout=layout, out_dtype=out_dtype
    )
    # The kernel broadcasts inp: expanding it here would copy it to [B, M, N].
    inp = realize_inputs(inp)

    batch_size = mat1.get_size()[0]
    counters["aten_mm_info"][f"aten.baddbmm_{batch_size}_{m}_{n}_{k}"] += 1
    log.info(
        "Tuned aten.baddbmm.dtype: batch_size=%s, m=%s, n=%s, k=%s, mat1_dtype=%s, mat2_dtype=%s, inp=%s, output_layout=%s",
        batch_size,
        m,
        n,
        k,
        mat1.get_dtype(),
        mat2.get_dtype(),
        inp.get_dtype(),
        layout,
    )

    kernel_inputs = MMKernelInputs(
        [inp, mat1, mat2], scalars=dict(alpha=alpha, beta=beta), out_dtype=out_dtype
    )
    choices = V.choices.get_template_configs(
        kernel_inputs,
        [aten_baddbmm_dtype],
        "baddbmm",
        kwarg_overrides={aten_baddbmm_dtype.uid: {"out_dtype": out_dtype}},
    )
    node, _ = autotune_select_algorithm(
        "baddbmm", choices, kernel_inputs.nodes(), layout
    )
    return node
