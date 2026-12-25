from __future__ import annotations

import dataclasses
import inspect
import logging
import typing
from typing import Any, TYPE_CHECKING

import sympy

import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.scheduler import MixOrderReduction
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._sympy.value_ranges import bound_sympy

from . import config
from .codecache import write_text
from .codegen.triton_utils import use_block_ptr_enabled
from .heuristics.template import get_template_heuristic
from .heuristics.template.triton import (
    _origami_enabled,
    BaseConfigHeuristic,
    CPUConfigHeuristic,
    CUDAConfigHeuristic,
    FlexAttentionConfigContext,
    IS_ROCM,
    MTIAConfigHeuristic,
    ROCmConfigHeuristic,
    XPUConfigHeuristic,
)
from .kernel_configs import kernel_config_rules, lookup_kernel_configs
from .kernel_inputs import KernelInputs, MMKernelInputs
from .kernel_template_choice import make_ktc_generator
from .metrics import get_metric_table, is_metric_table_enabled
from .runtime.hints import DeviceProperties, ReductionHint
from .scheduler import BaseSchedulerNode, Scheduler, WhyNoFuse
from .select_algorithm import ExternKernelChoice
from .utils import (
    _use_autotune_backend,
    get_current_backend,
    is_gpu,
    ModularIndexingUse,
)
from .virtualized import V


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from functools import partial

    from triton import Config as TritonConfig

    from . import ir
    from .codegen.common import BackendFeature, KernelTemplate
    from .codegen.simd_kernel_features import SIMDKernelFeatures
    from .codegen.triton import TritonKernel
    from .ir import ChoiceCaller
    from .kernel_configs import KernelConfig, KernelDescriptor
    from .kernel_template_choice import KernelTemplateChoice

    from torch.utils._ordered_set import OrderedSet  # isort: skip


log: logging.Logger = logging.getLogger(__name__)


if TYPE_CHECKING or not config.is_fbcode():

    def _maybe_log_inductor_mm_shape(
        kernel_inputs: KernelInputs,
        op_name: str,
        context_fn: Any = None,
    ) -> None:
        return

else:
    from torch._inductor.fb.shape_logging import (
        log_inductor_mm_shape as _maybe_log_inductor_mm_shape,
    )


class Sortable(typing.Protocol):
    """Anything that can be used as a list.sort() key (int/tuple/etc)"""

    def __lt__(self, other: typing.Self) -> bool: ...


@dataclasses.dataclass(frozen=True)
class MultiTemplateFusionDecision:
    """A backend's decision for fusing a MultiTemplateBuffer with a candidate.

    ``fuse=False`` declines the fusion. ``fuse=True`` accepts it with ``choice``,
    one of the buffer's Triton template choices, which the buffer is finalized to
    when the scheduler commits the fusion. ``choice`` may be omitted only if the
    buffer is already finalized to a Triton template. The scheduler declines an
    accepted fusion that has no valid template or fails a legality check.
    """

    fuse: bool
    choice: ChoiceCaller | None = None


@dataclasses.dataclass
class FusionScore:
    template_score: int
    node_type_score: int
    memory_score: int
    buffer_overlap_score: int
    proximity_score: int

    def __lt__(self, other):
        """
        node_type_score orders same-kind fusions above mixed-kind fusions unless
        the memory_score differs too much. Nested reduction candidates use -1
        so they rank below ordinary mixed-kind fusions; mix-order reductions
        are still scored through memory_score.

        buffer_overlap_score is prioritized below memory_score so that
        strict global memory savings (exact dep matches) are preferred
        over buffer overlap scoring (same buffer, different indexing).
        """
        threshold = 16
        if self.template_score != other.template_score:
            return self.template_score < other.template_score

        if (
            max(self.memory_score, other.memory_score)
            > min(self.memory_score, other.memory_score) * threshold
        ):
            return self.memory_score < other.memory_score

        return (
            self.node_type_score,
            self.memory_score,
            self.buffer_overlap_score,
            self.proximity_score,
        ) < (
            other.node_type_score,
            other.memory_score,
            other.buffer_overlap_score,
            other.proximity_score,
        )


def _backend_features(device_type: str | None) -> OrderedSet[BackendFeature] | None:
    """The features of device_type's Inductor backend; None without one."""
    if device_type is None:
        return None
    from .codegen.common import (
        get_backend_features,
        get_scheduling_for_device,
        init_backend_registration,
    )

    # the graph registers the backends and caches the lookup; decompositions
    # run before there is a graph
    cached = getattr(V.graph, "get_backend_features", None)
    if cached is None:
        init_backend_registration()
    if get_scheduling_for_device(device_type) is None:
        return None  # no Inductor backend, e.g. meta tensors during tracing
    return cached(device_type) if cached else get_backend_features(device_type)


def _numel_hint(numel: int | sympy.Expr | None) -> int | None:
    if numel is None:
        return None
    if isinstance(numel, sympy.Expr) and not numel.is_number:
        return V.graph.sizevars.optimization_hint(numel)
    return int(numel)


class InductorChoices:
    """
    This class contains a collection of default heuristics that affect performance of our generated
    code.  We try to not put correctness requirements in this file.

    You can override the choices made here by doing:

            class MyHeuristics(InductorChoices):
                ...

            torch._inductor.virtualized.V.set_choices_handler(MyHeuristics())

    Subclasses used with inductor_choices_class or register_inductor_choices
    must implement uuid() for cache key computation. When multiple handlers
    are configured, the first handler that overrides each method is used.
    """

    # Version of the torch._inductor.kernel_configs API that an override of
    # extra_kernel_configs targets. Overrides must set it; a mismatch disables them.
    kernel_config_api_version: int | None = None

    def get_config_heuristics(
        self, device_type: str | None = "cuda"
    ) -> BaseConfigHeuristic:
        if device_type == "cuda":
            if torch.version.hip is None:
                return CUDAConfigHeuristic()
            else:
                return ROCmConfigHeuristic()
        elif device_type == "xpu":
            return XPUConfigHeuristic()
        elif device_type == "cpu":
            return CPUConfigHeuristic()
        elif device_type == "mtia":
            return MTIAConfigHeuristic()
        else:
            return BaseConfigHeuristic()

    # Conv configs
    def get_conv_configs(
        self, device_type: str | None = "cuda"
    ) -> partial[Generator[TritonConfig, None, None]]:
        conv_heuristics = self.get_config_heuristics(device_type)
        return conv_heuristics.get_conv_configs()

    def get_depthwise_conv_configs(self, device_type: str | None = "cuda") -> list[Any]:
        heuristics = self.get_config_heuristics(device_type)
        return heuristics.get_depthwise_conv_configs()

    # Flex attention configs
    # TODO(coconutruben): break out flexattention/decode configs into the new retrieval mechanism
    def get_flex_attention_fwd_configs(
        self,
        head_dim: int,
        seq_len: sympy.Expr,
        dtype: torch.dtype,
        device_type: str | None = "cuda",
        v_head_dim: int | None = None,
    ) -> list[Any]:
        flex_heuristics = self.get_config_heuristics(device_type)
        return flex_heuristics.get_flex_attn_fwd_configs(
            head_dim, seq_len, dtype, v_head_dim
        )

    def refine_flex_attention_fwd_configs(
        self, configs: list[Any], context: FlexAttentionConfigContext
    ) -> list[Any]:
        """Return the forward configs to autotune, given the full attention context.

        The result may replace ``configs`` rather than subset it and must be
        non-empty unless ``configs`` is; a single config takes the lowering's
        one-config path.
        ``append_flex_attention_choices`` still receives the unrefined pool.
        Only the stock pool is refined: when the active handler overrides
        ``get_flex_attention_fwd_configs``, this base implementation returns the
        pool unchanged, including when an override of this method delegates here.
        """
        # The pool comes from the active handler. With composed choices that is
        # not necessarily the contributor this hook is bound to.
        handler = V.choices
        lookup = getattr(handler.get_flex_attention_fwd_configs, "__func__", None)
        if lookup is not _STOCK_FLEX_ATTENTION_FWD_CONFIGS:
            return configs
        flex_heuristics = handler.get_config_heuristics(context.device.type)
        refine = getattr(flex_heuristics, "refine_flex_attn_fwd_configs", None)
        return configs if refine is None else refine(configs, context)

    def get_flex_attention_bwd_configs(
        self,
        head_dim: int,
        dtype: torch.dtype,
        device_type: str | None = "cuda",
        v_head_dim: int | None = None,
    ) -> list[Any]:
        flex_heuristics = self.get_config_heuristics(device_type)
        return flex_heuristics.get_flex_attn_bwd_configs(head_dim, dtype, v_head_dim)

    def get_flex_decode_configs(
        self, head_dim: int, dtype: torch.dtype, device_type: str | None = "cuda"
    ) -> list[Any]:
        flex_heuristics = self.get_config_heuristics(device_type)
        return flex_heuristics.get_flex_decode_configs(head_dim, dtype)

    def append_flex_attention_choices(
        self,
        choices: list[Any],
        configs: list[Any],
        input_nodes: list[Any],
        subgraphs: list[Any],
        layout: Any,
        kernel_options: dict[str, Any],
        sparse_q_block_size: int,
        sparse_kv_block_size: int,
    ) -> list[Any]:
        """Append backend-specific forward flex-attention template choices.

        Default is a no-op. Subclasses may override to inject additional
        autotuning candidates (e.g. TLX templates in fbcode). ``configs`` is the
        unrefined pool; the Triton ``choices`` were built from the refined one.
        """
        return choices

    def append_flex_attention_backward_choices(
        self,
        choices: list[Any],
        configs: list[Any],
        input_nodes: list[Any],
        subgraphs: list[Any],
        layout: Any,
        kernel_options: dict[str, Any],
        sparse_q_block_size: int,
        sparse_kv_block_size: int,
        *,
        mutated_inputs: list[Any],
    ) -> list[Any]:
        """Append backend-specific backward flex-attention template choices.

        Default is a no-op. Subclasses may override to inject additional
        autotuning candidates. Backward calls provide sixteen input nodes, four
        subgraphs, and the output buffers in ``mutated_inputs``. The output
        buffers (dq and dv in ``mutated_inputs``, dk in ``layout``) may be wider
        than the inputs when the backward HOP is called with ``grad_dtype``.
        """
        return choices

    def _logging_context(self) -> dict[str, Any]:
        """Extra fields for the per-shape log row. Subclasses may override."""
        return {}

    def _finalize_template_configs(
        self,
        template_choices: dict[str, Generator[KernelTemplateChoice, None, None]],
        kernel_inputs: KernelInputs,
        templates: list[KernelTemplate | ExternKernelChoice],
        op_name: str,
        kwarg_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> list[KernelTemplateChoice]:
        """
        This method can be subclassed to perform any override/modification of the choices.
        The incoming parameters are cheap (generators), so you can do any overrides without
        incurring too much cost. Override this method to customize the kernel template choices
        before they are converted to ChoiceCaller objects, which is expensive on template codegen.

        The full list of arguments are here to facilitate any overrides you may want to do,
        as they can be used to start from scratch for each template if so desired.

        Args:
            template_choices: Dictionary mapping template UIDs to generators of KernelTemplateChoice objects
            kernel_inputs: MMKernelInputs containing input tensor nodes and matrix indices
            templates: List of template objects (KernelTemplate or ExternKernelChoice) in use
            op_name: Operation name (e.g., "bmm", "baddbmm", "addmm")
            kwarg_overrides: Optional dict of kwargs to override for each template heuristic

        Returns:
            Flattened list of KernelTemplateChoice objects across all templates
        """
        if isinstance(kernel_inputs, MMKernelInputs):
            _maybe_log_inductor_mm_shape(
                kernel_inputs, op_name, context_fn=self._logging_context
            )
        choices: list[KernelTemplateChoice] = []
        for choice_gen in template_choices.values():
            choices.extend(choice_gen)
        return choices

    def get_ktc(
        self,
        kernel_inputs: KernelInputs,
        template: KernelTemplate | ExternKernelChoice,
        op_name: str,
        kwarg_overrides: dict[str, Any] | None = None,
    ) -> Generator[KernelTemplateChoice, None, None]:
        """
        Utility to get the KernelTemplateChoice generator for a specific input.

        This is a per template/op call, whereas get_template_configs is an op wide call (all templates).
        Consider when overriding/using at which level you need to make decisions
        """
        # Extract device_type from kernel_inputs
        device_type = kernel_inputs.device_type
        if device_type is None:
            raise AssertionError("get_ktc requires a valid device type")
        # Extract template_name from the template object
        template_name = template.uid

        # Get the appropriate template-specific heuristic
        heuristic = get_template_heuristic(template_name, device_type, op_name)
        cs = heuristic.get_template_configs(
            kernel_inputs,
            op_name,
        )
        # adjust the kernel inputs to the template-specific heuristic, if needed
        # default here is to just return the kernel_inputs as is
        inputs_val = heuristic.adjust_kernel_inputs(kernel_inputs, op_name)
        extra_kwargs = heuristic.get_extra_kwargs(kernel_inputs, op_name)
        # Create KernelTemplateChoice generator using the moved function
        overrides = kwarg_overrides or {}
        return make_ktc_generator(
            template=template,
            cs=cs,
            extra_kwargs=extra_kwargs,
            overrides=overrides,
            layout=kernel_inputs.output_layout(),
            inputs=inputs_val,
        )

    def _need_to_fix_layout(
        self,
        adjusted_choices: list[KernelTemplateChoice],
        op_name: str,
    ) -> bool:
        """Return True if any active backend requires fixed (non-flexible) tensor layouts."""
        # TODO: debug and fix
        # NOTE: on mps, we see issues with flexible layouts on baddmm. This check just makes sure
        # that for mps, everything stays as it was before this optimization
        if len(adjusted_choices) > 0:
            if adjusted_choices[0].inputs.device_type == "mps" and op_name not in [
                "mm",
                "addmm",
            ]:
                return True

        # Origami requires fixed layouts (grid/workgroup mappings depend on exact
        # strides). Gate on IS_ROCM so a stray TORCHINDUCTOR_ORIGAMI=1 on CUDA
        # doesn't disable flexible layouts unnecessarily. Also gate on max-autotune:
        # origami only contributes configs under autotuning, so with it off there is
        # nothing that needs fixed strides and flexible layouts should be preserved
        # (matches non-origami behavior).
        if (
            _origami_enabled()
            and IS_ROCM
            and (config.max_autotune or config.max_autotune_gemm)
        ):
            return True
        # Since the following backends are not using get_mm_configs yet through the singular call,
        if not (config.max_autotune or config.max_autotune_gemm):
            if not config.max_autotune_allow_flexible_layouts and op_name not in [
                # The historical implementation for mm and addmm allowed had flexible layouts in the
                # not max-autotune world
                "mm",
                "addmm",
            ]:
                # TODO: deprecate this by migrating users to the new behavior
                return True
            # Templates need a fixed layout. Only extern choices can keep a
            # flexible one.
            return any(
                not isinstance(ktc.template, ExternKernelChoice)
                for ktc in adjusted_choices
            )

        if not config.max_autotune_allow_flexible_layouts:
            # we always need to fix the layout
            return True

        # Since the following backends are not using get_template_configs yet through the singular call,
        # we don't know if they are a valid choice or not. Instead, just skip the optimization
        # defensively.
        # TODO(coconutruben): remove this once CPP,CK,CUTLASS are supported
        if _use_autotune_backend("CUTLASS"):
            return True
        if _use_autotune_backend("CK") or _use_autotune_backend("CKTILE"):
            return True
        if _use_autotune_backend("CPP"):
            return True
        return any(
            not isinstance(ktc.template, ExternKernelChoice) for ktc in adjusted_choices
        )

    def get_template_configs(
        self,
        kernel_inputs: KernelInputs,
        templates: list[KernelTemplate | ExternKernelChoice],
        op_name: str,
        kwarg_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> list[ChoiceCaller]:
        """
        Get list of ChoiceCallers for MM templates using template-specific heuristics.

        Args:
            kernel_inputs: MMKernelInputs containing input tensor nodes and matrix indices
            layout: Output layout
            templates: List of template objects (KernelTemplate or ExternKernelChoice)
            op_name: Operation name (e.g., "bmm", "baddbmm", "addmm", "mm_plus_mm")
            kwarg_overrides: Optional dict of kwargs to override for each template heuristic,
                             indexed by template.uid. These only override the per config kwargs, not the extra kwargs
        Returns:
            List of ChoiceCaller objects from the templates
        """
        if kwarg_overrides is None:
            kwarg_overrides = {}
        input_tensors = kernel_inputs.nodes()
        if len(input_tensors) < 2:
            raise ValueError(f"Need at least 2 input tensors, got {len(input_tensors)}")
        layout = kernel_inputs.output_layout()
        # First pass: Create dict of template.uid to generator of KernelTemplateChoice objects
        template_choices = {}
        for template in templates:
            template_choices[template.uid] = self.get_ktc(
                kernel_inputs,
                template,
                op_name,
                kwarg_overrides.get(template.uid, {}),
            )

        # Second pass: Adjust the template choices
        adjusted_choices = self._finalize_template_configs(
            template_choices,
            kernel_inputs,
            templates,
            op_name,
            kwarg_overrides,
        )
        # Layout optimization: if all choices are ExternKernelChoice and layout is FixedLayout, convert to FlexibleLayout
        if self._need_to_fix_layout(adjusted_choices, op_name):
            layout = kernel_inputs.output_layout(flexible=False)
            for ktc in adjusted_choices:
                ktc.layout = layout
                # for good measure, delete the cached ChoiceCaller from the ktc if it existed.
                # ExternKernelChoice are cheap to generate
                if hasattr(ktc, "_choice"):
                    del ktc._choice
        # Third pass: Convert to ChoiceCaller objects
        callers = [ktc.choice for ktc in adjusted_choices if ktc.choice is not None]

        if config.cuda.autotune_tunableop_dynamic_dims_wildcard:
            # Only ExternKernelCaller (aten) reads this mask to drive TunableOp
            # wildcard persistence; Triton/CUTLASS callers ignore it. Imported
            # here rather than at module scope to avoid an import cycle.
            from torch._inductor.select_algorithm import ExternKernelCaller

            mask = kernel_inputs.dynamic_dim_mask(op_name)
            for caller in callers:
                if isinstance(caller, ExternKernelCaller):
                    caller.tunable_dyn_dims_mask = mask

        return callers

    def use_native_matmul(self, mat1: ir.IRNode, mat2: ir.IRNode) -> bool:
        """Lower mat1 @ mat2 to Inductor's ops.dot, which generates a fused matmul
        natively, instead of an extern kernel or a template. For relu(a @ b) on the
        Triton backend:

            False: extern_kernels.mm(arg0_1, arg1_1, out=buf0)
                   triton_poi_fused_relu_0.run(buf1, ...)
            True:  triton_red_fused_mm_relu_0.run(buf1, arg0_1, arg1_1, ...)

        use_native_matmul() in kernel/mm_common.py asks this while lowering mm,
        bmm, addmm, baddbmm and mm_plus_mm, after the checks that hold for any
        backend (BF16x9, unbacked sizes). A dot cannot go back to the extern
        kernel: the device's scheduling emits it. This default holds the checks
        of Triton's native matmul codegen. An override replaces them: it returns
        True only for matmuls its backend's scheduling emits (another
        config.cuda_backend's), and calls super() for the rest.
        """
        if not config.triton.native_matmul:
            return False
        # If tma matmul is on, don't do native matmul
        if (
            config.triton.enable_persistent_tma_matmul
            and torch.utils._triton.has_triton_tma_device()
        ):
            raise AssertionError("native matmul doesn't support tma codegen yet")
        # Currently only enable native matmul for default indexing.
        # TODO: support block ptr
        if use_block_ptr_enabled():
            raise AssertionError("native matmul doesn't support block_ptr codegen yet")
        device_type = mat1.get_device_or_error().type
        # Currently, tl.dot only supports following dtypes
        dtypes = (torch.int8, torch.uint8, torch.float16, torch.bfloat16, torch.float32)
        # (..., M, K) @ (..., K, N)
        m, k, n = mat1.get_size()[-2], mat1.get_size()[-1], mat2.get_size()[-1]
        sizevars = V.graph.sizevars
        return (
            device_type in ("cuda", "xpu")
            and get_current_backend(device_type) == "triton"
            and mat1.get_dtype() in dtypes
            and mat2.get_dtype() in dtypes
            # Consider the shape (m,k,n) > 1
            # TODO : support when size = 1
            and not any(sizevars.statically_known_leq(s, 1) for s in (m, k, n))
        )

    def triton_kernel_kwargs(
        self,
        kernel_cls: type[TritonKernel],
        features: SIMDKernelFeatures,
        groups: list[sympy.Expr],
        kernel_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Hook to change the kwargs passed to TritonKernel, used to apply fixed configurations"""
        return kernel_kwargs

    def extra_kernel_configs(self, kernel: KernelDescriptor) -> Sequence[KernelConfig]:
        """Hook to add autotuning configs to a generated Triton kernel. Called once
        per kernel at codegen; see torch._inductor.kernel_configs."""
        rules = kernel_config_rules(config.triton.extra_kernel_configs)
        return lookup_kernel_configs(rules, kernel)

    def override_best_choice(
        self,
        best_choice: ChoiceCaller,
        timings: dict[ChoiceCaller, float],
    ) -> ChoiceCaller:
        """Hook to override the autotuning best choice after benchmarking."""
        return best_choice

    def extern_choice_preference(self, timings: dict[ChoiceCaller, float]) -> float:
        """Factor by which another choice must beat the fastest ExternKernelCaller
        choice of an autotuned op, given the op's benchmark ``timings``. It applies
        at autotuning selection, in ``MultiTemplateBuffer.get_min_choice`` and in
        the MultiTemplateBuffer fusion decisions, and gates near-tie re-benchmarking
        (config.max_autotune_near_tie_rebenchmark_reps); values <= 1.0 disable it.
        The default is config.max_autotune_extern_gemm_preference."""
        return config.max_autotune_extern_gemm_preference

    def multi_template_fusion_decision(
        self,
        scheduler: Scheduler,
        multi_node: ir.MultiTemplateBuffer,
        other_nodes: Sequence[BaseSchedulerNode],
        epilogue: bool,
    ) -> MultiTemplateFusionDecision | None:
        """Hook to decide a MultiTemplateBuffer fusion instead of benchmarking it.

        Called from ``Scheduler.speedup_by_fusion`` for a pair where one side's
        template node is a MultiTemplateBuffer; ``other_nodes`` are the nodes of
        the other side, an epilogue if ``epilogue`` else a prologue. Returning
        None keeps the default benchmark-based decision. Decisions are immediate
        (they do not compete as pending template fusions); an accepted one is
        committed right away if it passes the scheduler's legality checks. Not
        consulted when ``config.multi_kernel_hints`` is set. The hook should not
        mutate state.
        """
        return None

    def customize_fused_kernel_name(self, fused_name: str, src_code: str) -> str:
        """Hook to transform fused kernel names during codegen"""
        return fused_name

    def use_modular_indexing(
        self,
        device: torch.device | str | None,
        *,
        numel: int | sympy.Expr | None = None,
        reduction_numel: int | sympy.Expr | None = None,
        kind: ModularIndexingUse | Callable[[], ModularIndexingUse],
    ) -> bool:
        """
        Decide whether a load/store index may contain ModularIndexing/FloorDiv
        of loop variables (True) or must use the affine alternative: realizing
        a dim-merging view, splitting a reduction at a dim boundary, lowering
        repeat/roll/strided slice_scatter without modular arithmetic, keeping
        %, // index arithmetic behind an indirect variable, or undoing a loop
        reindexing during fusion that leaves a non-affine index. kind names
        the construct and device is the device of the affected kernel. Every
        call site passes numel, the number of elements that kernel touches
        (an int or an expression of the graph's size variables); a reduction
        also passes reduction_numel, the number of elements reduced into each
        output, so that an override can tell 64 sums of 4097 elements from
        4097 sums of 64. A callable kind (View.create classifies a view by
        tracing its loads) is only called when the answer depends on it.

        config.avoid_modular_indexing forces the answer. Otherwise backends
        that declare BackendFeature.PREFER_AFFINE_INDEXING (MTIA, Pallas) get
        affine indices, everything that is not a Triton GPU backend
        (including a device without an Inductor backend, such as meta tensors
        during tracing) inlines as before, and Triton GPU backends (CUDA,
        ROCm, XPU and out-of-tree ones) follow what benchmarks on CUDA
        showed: splitting a reduction at a dim boundary when its flat split
        loads through FloorDiv/ModularIndexing and iterating a strided
        slice_scatter in split space are faster at nearly every size (a
        reduction over dims that are row-major contiguous in every operand
        keeps the flat split, which leaves only the modulus of its masked
        tail; reductions over the same ranges that read a common buffer split
        alike so that they still fuse, the first one lowered deciding, which
        makes the answer to "reduction_linear" also keep the flat split of a
        later sibling whose loads need ModularIndexing), realizing a merged
        view only pays off for large tensors of fresh compute when it costs
        no pass of its own (kind "view": several users, or computed from the
        result of a reduction over the same elements, reading its large
        inputs in row-major order; "view_pass" and a copy of an existing
        buffer never do), and the alternatives to %, // for repeat, roll,
        index arithmetic and loop reindexing are slower than the modular
        index. The one exception that holds in every mode: index arithmetic
        on an affine-preferring backend without indirect indexing (Pallas)
        has no affine form there and stays inlined.
        TORCHINDUCTOR_AVOID_MODULAR_INDEXING=0 restores inlining on
        every backend; with the heuristic, the reductions that split at a dim
        boundary on Triton GPUs regroup partial sums and no longer match the
        previous release bitwise, except under config.batch_invariant, which
        keeps the flat split. Of the sizes, the heuristic only uses numel, for
        views.
        """
        from .codegen.common import BackendFeature
        from .ir import get_device_type, is_triton

        if config.avoid_modular_indexing is not None and kind != "index":
            return not config.avoid_modular_indexing
        if isinstance(device, str):
            device = torch.device(device)
        device_type = get_device_type(device)
        features = _backend_features(device_type)
        if (
            kind == "index"
            and features is not None
            and BackendFeature.PREFER_AFFINE_INDEXING in features
            and BackendFeature.INDIRECT_INDEXING not in features
        ):
            return True  # a gather can only be expressed as a direct index here
        if config.avoid_modular_indexing is not None:
            return not config.avoid_modular_indexing
        if device_type is None or features is None:
            return True
        if BackendFeature.PREFER_AFFINE_INDEXING in features:
            return False
        if not (is_gpu(device_type) and is_triton(device_type)):
            return True
        if callable(kind):
            # every view kind inlines below the threshold, so skip the trace
            hint = _numel_hint(numel)
            if hint is not None and hint < config.realize_modular_view_min_numel:
                return True
            kind = kind()
        if kind == "reduction":
            # the dim-aligned split is not stable across batch sizes
            # everywhere the flat split is
            return config.batch_invariant
        if kind == "slice_scatter":
            return False
        if kind == "view":
            hint = _numel_hint(numel)
            return hint is None or hint < config.realize_modular_view_min_numel
        return True

    def use_concat_kernel_for_cat(
        self,
        device: torch.device | None,
        *,
        dim: int,
        ndim: int,
        num_inputs: int,
        num_gather_inputs: int,
        numel: int | sympy.Expr | torch.SymInt,
        has_pointwise_consumer: bool,
    ) -> bool:
        """
        Lower a cat that would otherwise be one horizontally fused pointwise
        kernel as a ConcatKernel instead, each input computed into its own slice
        of the output. A pointwise cat evaluates every input's masked load and
        index math for each output element, which is slow when many inputs read
        through a gather (indirect_indexing, e.g. embedding or index_select).

        Asked by the aten.cat lowering, and by the cat_convert_sink post-grad
        pattern (with has_pointwise_consumer reflecting whether the cast output
        only feeds pointwise ops). numel is the output size: an int or SymInt
        from the FX graph, or a sympy expression while lowering.

        The default takes innermost-dim CUDA cats with more than
        config.max_pointwise_cat_inputs_innermost_dim inputs (None turns it
        off), at least pointwise_cat_innermost_dim_min_gather_inputs gathers,
        at least pointwise_cat_innermost_dim_min_numel elements and no pointwise
        consumer. ROCm is excluded: a merged narrow-slice kernel returned wrong
        values there.
        """
        max_inputs = config.max_pointwise_cat_inputs_innermost_dim
        if (
            max_inputs is None
            or num_inputs <= max_inputs
            or has_pointwise_consumer
            or device is None
            or device.type != "cuda"
            or torch.version.hip is not None
            or dim != ndim - 1
            or num_gather_inputs < config.pointwise_cat_innermost_dim_min_gather_inputs
        ):
            return False
        min_numel = config.pointwise_cat_innermost_dim_min_numel
        if isinstance(numel, sympy.Expr):
            return V.graph.sizevars.statically_known_geq(numel, min_numel)
        return statically_known_true(numel >= min_numel)

    @staticmethod
    def should_use_cooperative_reduction(
        device: torch.device, numel: sympy.Expr, reduction_numel: sympy.Expr
    ) -> bool:
        """Heuristic to decide if a cooperative reduction should be used."""
        if config.triton.force_cooperative_reductions:
            return True
        if not config.triton.cooperative_reductions or device.type == "cpu":
            return False

        xhint = V.graph.sizevars.optimization_hint(numel, fallback=2)
        if xhint <= 8:
            threshold = 32768 * xhint
        elif xhint <= 16:
            threshold = 2097152
        else:
            return False
        # TODO(jansel): should this default on for dynamic shapes?
        # TODO(laith) What if hint(reduction_numel) >= threshold ?
        # shall we compare hints instead
        return V.graph.sizevars.statically_known_geq(reduction_numel, threshold)

    @staticmethod
    def should_use_persistent_reduction(
        features: SIMDKernelFeatures,
        cooperative_reduction: bool,
    ) -> bool:
        """
        Heuristic to decide if a persistent reduction should be used.
        """
        if not config.triton.persistent_reductions:
            return False
        reduction_hint = features.get_reduction_hint()
        rblock = features.strict_reduction_rblock()
        if rblock is not None and not features.has_strict_multirow_reduction():
            if not (
                V.graph.sizevars.statically_known_geq(rblock, features.reduction_numel)
            ):
                return False
        threshold = {
            ReductionHint.INNER: 1024,
        }.get(reduction_hint, 64)

        if reduction_hint not in (
            ReductionHint.INNER,
            ReductionHint.OUTER_TINY,
        ):
            bounds = bound_sympy(features.reduction_numel)
            lower = bounds.lower
            upper = bounds.upper

            if not all(
                (
                    (isinstance(bound, int) or bound.is_constant())
                    and not torch.utils._sympy.numbers.is_infinite(bound)
                )
                for bound in (lower, upper)
            ):
                return False

            lower = next_power_of_2(int(lower))
            upper = next_power_of_2(int(upper))

            # If we are coalescing on xblock (not ReductionHint.INNER) and this is not a tiny kernel
            # (not ReductionHint.OUTER_TINY), do not use persistent reduction if it induces tile
            # quantization. Persistent reduction forces rblock == rnumel, if the bounds between lower
            # and upper are large, for the lower values we will be masking off large % of read/writes,
            # when we could expand the coalescing xblock instead.
            if lower != upper:
                return False

        if cooperative_reduction:
            # The RSPLIT of cooperative reductions means each thread block is operating on fewer elements
            # The default fallback will be used if optimizations hint is not provided. The default fallback
            # is >> 32.
            threshold *= 32 // min(
                V.graph.sizevars.optimization_hint(features.numel), 32
            )

        # If multi_kernel is enabled, we do more aggressive persistent reduction.
        # This may result in some persistent reductions slower than the
        # corresponding non-persistent reductions. BenchmarkedMultiKernel will do benchmarking
        # to pick the faster one.
        if config.triton.multi_kernel:
            threshold *= 16

        return V.graph.sizevars.statically_known_leq(
            features.reduction_numel, threshold
        )  # type: ignore[arg-types]

    def _inner_reduction_no_split_threshold(
        self,
        props: DeviceProperties,
        xnumel: int,
        num_sm: int,
    ) -> int:
        # Benchmark results from two scenarios:
        # (1) Standalone ops/small models: CPU wall time measures end-to-end
        #     latency and generally prefers a large no-split threshold.
        # (2) Sections inside large compiled models: kernel/device time is the
        #     local codegen signal and prefers the smaller xnumel-dependent
        #     threshold. Kernel launch overhead is amortized by cuda-graph.
        # Benchmarked ops: sum, entropy, RMSNorm, Welford, GroupNorm(+SiLU),
        # plus Stable Diffusion v1.5 UNet batch-1/8 validation.
        # Chosen GB200 thresholds: 32768 for xnumel < num_sm, otherwise 40960.
        # Reducing these thresholds further did not improve scenario (2), but
        # hurts scenario (1).
        # On ROCm major is the gfx major, not an NVIDIA SM version.
        if props.type == "cuda" and props.major is not None and props.major >= 10:
            if xnumel < num_sm:
                return 32768
            return 40960
        return 8192

    def reduction_split_factor(
        self,
        device: torch.device,
        reduction_numel_hint: int,
        numel_hint: int,
        inner_reduction: bool,
    ) -> int:
        """Heuristic to decide the RSPLIT used for split reductions.
        When a reduction has a small number of outputs there is not enough parallelism,
        so we will do the reduction in two phases."""
        props = DeviceProperties.create(device)
        num_sm = props.multi_processor_count
        warp_size = props.warp_size_or_default
        max_threads_per_sm = (
            props.max_threads_per_multi_processor
            if props.max_threads_per_multi_processor is not None
            else 2048
        )
        min_elements_per_thread = warp_size
        max_elements_per_thread = 512
        threads_per_sm = max_threads_per_sm
        min_elements_per_device = min_elements_per_thread * num_sm * threads_per_sm
        max_elements_per_device = max_elements_per_thread * num_sm * threads_per_sm
        num_warps = 8
        num_threads = warp_size * num_warps

        if inner_reduction:
            # do heuristics that's close to eager mode for split inner reduction
            # we leak reduction autotune configs here, and will need to refactor to avoid this later
            if numel_hint >= 2 * num_sm:  # don't split if there are enough outputs
                return 1
            no_split_threshold = self._inner_reduction_no_split_threshold(
                props, numel_hint, num_sm
            )
            if reduction_numel_hint <= no_split_threshold:
                return 1
            if reduction_numel_hint * numel_hint <= min_elements_per_device:
                split_size = min_elements_per_thread
            elif reduction_numel_hint * numel_hint < max_elements_per_device:
                target_blocks = num_sm * threads_per_sm // (2 * num_threads)
                blocks_per_output = (target_blocks + numel_hint - 1) // numel_hint
                tmp_split_size = (
                    reduction_numel_hint + num_threads * blocks_per_output - 1
                ) // (num_threads * blocks_per_output)
                divisors = sympy.divisors(reduction_numel_hint)
                closest = min(divisors, key=lambda x: abs(x - tmp_split_size))
                if abs(closest - tmp_split_size) < 30:
                    # prefer even splits, but never smaller than min_elements_per_thread
                    split_size = max(closest, min_elements_per_thread)
                else:
                    split_size = tmp_split_size
            else:
                divisors = sympy.divisors(reduction_numel_hint)
                closest = min(divisors, key=lambda x: abs(x - max_elements_per_thread))
                if abs(closest - max_elements_per_thread) < 50:
                    # prefer even splits
                    split_size = closest
                else:
                    split_size = max_elements_per_thread
            return (reduction_numel_hint + split_size * num_threads - 1) // (
                split_size * num_threads
            )
        else:
            # TODO the best heuristic currently has XBLOCK (corresponding to numel_hint) 128
            # extend to even smaller number of outputs
            rvals_per_thread = 4  # comes from heuristics, refactor to not leak here
            xvals_per_block = 128
            xblocks = (numel_hint + xvals_per_block - 1) // xvals_per_block
            if reduction_numel_hint * numel_hint < min_elements_per_device:
                split_size = min_elements_per_thread
            elif reduction_numel_hint * numel_hint < max_elements_per_device:
                target_blocks = num_sm * threads_per_sm // (num_threads)
                target_blocks = (target_blocks + xblocks - 1) // xblocks
                tmp_split_size = (
                    reduction_numel_hint + rvals_per_thread * target_blocks - 1
                ) // (rvals_per_thread * target_blocks)
                divisors = sympy.divisors(reduction_numel_hint)
                closest = min(divisors, key=lambda x: abs(x - tmp_split_size))
                if abs(tmp_split_size - closest) < 20:
                    split_size = max(closest, min_elements_per_thread)
                else:
                    split_size = tmp_split_size
            else:
                divisors = sympy.divisors(reduction_numel_hint)
                closest = min(divisors, key=lambda x: abs(x - max_elements_per_thread))
                if abs(closest - max_elements_per_thread) < 50:
                    # prefer even splits
                    split_size = closest
                else:
                    split_size = max_elements_per_thread

            return (reduction_numel_hint + rvals_per_thread * split_size - 1) // (
                rvals_per_thread * split_size
            )

    @staticmethod
    def can_fuse(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """
        Heuristics to prevent fusion applied to both horizontal and vertical fusions.  Heuristics here should not
        be needed for correctness and tweaking them may yield additional performance.

        See also some related heuristics that can be changed via config:
            - config.triton.tiling_prevents_pointwise_fusion
            - config.triton.tiling_prevents_reduction_fusion
            - config.aggressive_fusion (will cause this function to be called more times)
        """
        if shared_data_score == 0 and (
            not config.aggressive_fusion or node1.is_reduction() or node2.is_reduction()
        ):
            if is_metric_table_enabled("fusion_failure_due_to_indexing_mismatch"):
                common_buf_names: OrderedSet[str] = (
                    node1.read_writes.buffer_names() & node2.read_writes.buffer_names()
                )
                if len(common_buf_names) > 0:
                    get_metric_table("fusion_failure_due_to_indexing_mismatch").add_row(
                        # pyrefly: ignore [bad-argument-type]
                        lambda: {
                            "pre_grad_graph_id": V.graph.graph_id,
                            "post_grad_graph_id": V.graph.post_grad_graph_id,
                            "node1_name": node1.get_name(),
                            "node2_name": node2.get_name(),
                            "node1_debug_str": write_text(node1.debug_str()),
                            "node2_debug_str": write_text(node2.debug_str()),
                            "common_buffer_names": list(common_buf_names),  # type: ignore[dict-item]
                            "failure_reason": scheduler.decide_fusion_fail_reason(
                                node1, node2, common_buf_names
                            ),
                        }
                    )

                    WhyNoFuse(node1, node2)("no shared data due to indexing mismatch")
                    return False
            WhyNoFuse(node1, node2)("no shared data")
            return False  # heuristic not needed for correctness

        if (
            not node1.is_foreach()
            and not node2.is_foreach()
            and len(node1.get_nodes()) + len(node2.get_nodes()) > config.max_fusion_size
        ):
            WhyNoFuse(node1, node2)("exceeds max fusion")
            return False  # heuristic not needed for correctness

        if scheduler.can_fusion_increase_peak_memory(node1, node2):
            WhyNoFuse(node1, node2)("Fusion will increase peak memory")
            return False

        if (
            config.max_fusion_unique_io_buffers is not None
            and scheduler.fusion_prevent_too_many_reads_and_writes(
                node1,
                node2,
                config.max_fusion_unique_io_buffers,
            )
        ):
            WhyNoFuse(node1, node2)("fusion_prevent_too_many_reads_and_writes")
            return False

        return True

    @staticmethod
    def can_fuse_vertical(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """Hook for heuristics to prevent vertical (producer/consumer) fusions"""
        return True

    @staticmethod
    def can_fuse_horizontal(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """Hook for heuristics to prevent horizontal (consumer/consumer) fusions"""
        if MixOrderReduction.can_fuse(node1, node2):
            # For mix order reduction, we disregard shared data or
            # distance.
            return True
        if shared_data_score < config.score_fusion_memory_threshold:
            WhyNoFuse(node1, node2)("score_fusion_memory_threshold")
            return False
        if scheduler.are_long_distant_nodes(node1, node2):
            WhyNoFuse(node1, node2)(
                "Nodes are too far away. Fusing them may increase peak memory."
            )
            return False
        return True

    @staticmethod
    def score_fusion(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
    ) -> Sortable:
        """
        Assign a score (higher comes first) to the fusion of node1 and node2.
        When different fusions conflict with each other, this is the way we
        decide what order to run them in.

        Our current score is based on:
        - The type of fusion (template/reduction/etc)
        - Estimate of the saved memory operations
        - Fusions closer together in original graph order
        """

        memory_score, buffer_overlap_score, is_mix_order_reduction = (
            scheduler.score_fusion_memory(
                node1, node2, return_is_mix_order_reduction=True
            )
        )
        proximity_score = -max(
            abs(node1.min_order - node2.max_order),
            abs(node2.min_order - node1.max_order),
        )

        # prologue fusion always last
        if node2.is_template():
            template_score = 0
        else:
            template_score = 1 + (
                (node1.is_template() == config.epilogue_fusion_first)
                and memory_score > 0
            )

        node_type_score = int(
            node1.is_reduction() == node2.is_reduction() and memory_score > 0
        )
        if (
            config.triton.nested_reduction
            and node1.is_reduction()
            and node2.is_reduction()
            and node1.get_operation_names() & node2.ancestors
        ):
            # Mix-order reductions are sibling reductions. Only dependent
            # cross-reduction-size reductions get the lower nested score here.
            _, (_, rnumel1) = node1.group
            _, (_, rnumel2) = node2.group
            if not V.graph.sizevars.statically_known_equals(rnumel1, rnumel2):
                node_type_score = -1

        return FusionScore(
            template_score,
            node_type_score,
            memory_score,
            buffer_overlap_score,
            proximity_score,
        )


_STOCK_FLEX_ATTENTION_FWD_CONFIGS = InductorChoices.get_flex_attention_fwd_configs

InductorChoicesFactory: typing.TypeAlias = typing.Callable[[], InductorChoices]
InductorChoicesFactoryConfig: typing.TypeAlias = InductorChoicesFactory | None

_registered_inductor_choices: dict[str, InductorChoicesFactory] = {}


def _validate_choice_uuid(
    key: str, choice: InductorChoices
) -> typing.Callable[[], Any]:
    uuid = getattr(choice, "uuid", None)
    if not callable(uuid):
        raise RuntimeError(
            f"InductorChoices contributor {key!r} does not implement uuid(). "
            "Implement uuid() for cache key participation."
        )
    return uuid


class _ComposedInductorChoices(InductorChoices):
    """Use the first contributor that overrides each InductorChoices hook."""

    def __init__(self, choices: list[InductorChoices]) -> None:
        super().__init__()
        self._choices = tuple(choices)
        self._dispatchers: dict[str, typing.Callable[..., Any] | None] = {}

    def __getattribute__(self, name: str) -> Any:
        try:
            attributes = object.__getattribute__(self, "__dict__")
        except AttributeError:
            return object.__getattribute__(self, name)
        if name in attributes:
            return attributes[name]

        dispatchers = attributes.get("_dispatchers")
        if dispatchers is None:
            return object.__getattribute__(self, name)
        if name in dispatchers:
            dispatcher = dispatchers[name]
            if dispatcher is None:
                return object.__getattribute__(self, name)
            return dispatcher

        default = inspect.getattr_static(InductorChoices, name, None)
        if name == "uuid" or not (
            callable(default) or isinstance(default, (classmethod, staticmethod))
        ):
            dispatchers[name] = None
            return object.__getattribute__(self, name)

        dispatcher = None
        owner = ""
        choices = object.__getattribute__(self, "_choices")
        for choice in choices:
            if inspect.getattr_static(choice, name) is default:
                continue
            if dispatcher is not None:
                log.warning(
                    "InductorChoices hook %r is overridden by both %s and %s; "
                    "list order selects %s",
                    name,
                    owner,
                    type(choice).__name__,
                    owner,
                )
                continue
            dispatcher = getattr(choice, name)
            owner = type(choice).__name__

        dispatchers[name] = dispatcher
        if dispatcher is None:
            return object.__getattribute__(self, name)
        return dispatcher

    def uuid(self) -> tuple[str, tuple[Any, ...]]:
        return (
            "composed_inductor_choices",
            tuple(
                _validate_choice_uuid(f"config:{index}", choice)()
                for index, choice in enumerate(self._choices)
            ),
        )


def create_inductor_choices(
    factory: InductorChoicesFactoryConfig,
) -> InductorChoices:
    return _create_inductor_choices(factory, registered_inductor_choices())


def _create_inductor_choices(
    factory: InductorChoicesFactoryConfig,
    registrations: tuple[tuple[str, InductorChoicesFactory], ...],
) -> InductorChoices:
    if not registrations:
        return InductorChoices() if factory is None else factory()

    factories = list(registrations)
    if factory is not None:
        factories.insert(0, ("config", factory))

    choices = []
    for key, choice_factory in factories:
        choice = choice_factory()
        if not isinstance(choice, InductorChoices):
            raise TypeError(
                "Inductor choices factories must return InductorChoices instances, "
                f"got {type(choice).__qualname__} from {key!r}"
            )
        _validate_choice_uuid(key, choice)
        choices.append(choice)

    if len(choices) == 1:
        return choices[0]
    return _ComposedInductorChoices(choices)


def registered_inductor_choices() -> tuple[tuple[str, InductorChoicesFactory], ...]:
    return tuple(_registered_inductor_choices.items())


def register_inductor_choices(key: str, factory: InductorChoicesFactory) -> None:
    global _registered_inductor_choices
    registrations = dict(_registered_inductor_choices)
    registrations[key] = factory
    handler = _create_inductor_choices(
        config.inductor_choices_class, tuple(registrations.items())
    )
    _registered_inductor_choices = registrations
    V.set_choices_handler(handler)


def unregister_inductor_choices(key: str) -> None:
    global _registered_inductor_choices
    registrations = dict(_registered_inductor_choices)
    registrations.pop(key, None)
    handler = _create_inductor_choices(
        config.inductor_choices_class, tuple(registrations.items())
    )
    _registered_inductor_choices = registrations
    V.set_choices_handler(handler)


def inductor_choices_cache_key(factory: InductorChoicesFactoryConfig) -> Any:
    if factory is None and not _registered_inductor_choices:
        return None
    choice = create_inductor_choices(factory)
    uuid = getattr(choice, "uuid", None)
    if not callable(uuid):
        raise RuntimeError(
            f"Config 'inductor_choices_class' is set to {factory} which does not "
            "implement uuid(). Implement uuid() for cache key participation."
        )
    return uuid()
