# mypy: allow-untyped-defs
"""
NVIDIA Universal GEMM (NVGEMM) backend for PyTorch Inductor.

This module provides integration with the cutlass.operators library to enable
high-performance GEMM kernels for NVIDIA GPUs.
"""

import contextlib
import itertools
import math
import re
from enum import auto, Enum
from typing import Any, Literal

import sympy

import torch
from torch._inductor import config
from torch._inductor.autotune_process import (
    BenchmarkRequest,
    GPUDeviceBenchmarkMixin,
    TensorMeta,
)
from torch._inductor.codegen.cuda.cuda_env import get_cuda_arch
from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
    _compile_nvgemm,
    _create_gemm_arguments,
    _create_gemm_cache_key,
    _current_target_sm,
    _get_scaled_gemm_modes,
    _make_disk_config_key,
    _NVGEMM_BIAS_ADD_EPILOGUE_FINGERPRINT,
    _NVGEMM_BIAS_ADD_EPILOGUE_SOURCE,
    _rewrap_efc_compiled_obj,
    _unwrap_efc_compiled_obj,
    CuTeDSLEpilogueArguments,
)
from torch._inductor.heuristics.template.nv_universal_gemm import (
    get_nvgemm_heuristics,
    is_nvfp4_problem,
    kernel_uses_pdl,
    nvgemm_cold_cache_shape,
    nvgemm_cudagraph_unroll,
    nvgemm_max_configs,
    prefer_pdl_kernels,
    use_nvfp4_pdl,
    use_swap_ab_for_scaled_gemm,
)
from torch._inductor.ir import (
    Buffer,
    ChoiceCaller,
    FixedLayout,
    Layout,
    PermuteView,
    ReductionEpilogue,
    TensorBox,
)
from torch._inductor.kernel.gemm_epilogue import GemmEpiloguePlan, GemmReductionPlan
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.utils import (
    ensure_nv_universal_gemm_available,
    get_dtype_size,
    sympy_product,
)
from torch._inductor.virtualized import V
from torch._logging import getArtifactLogger
from torch.utils._sympy.functions import FloorDiv


log = getArtifactLogger(__name__, "output_code")


class GemmVariant(Enum):
    """
    Enum for different GEMM operation types supported by NVIDIA Universal GEMM.
    """

    GEMM = auto()

    GROUPED_GEMM = auto()

    SCALED_GEMM = auto()

    @property
    def op_name(self) -> str:
        """Return the operation name for logging and naming."""
        if self == GemmVariant.GROUPED_GEMM:
            return "nv_universal_grouped_gemm"
        if self == GemmVariant.SCALED_GEMM:
            return "nv_universal_scaled_gemm"
        return "nv_universal_gemm"

    def supports_reduction(self, plan: GemmReductionPlan) -> bool:
        """Whether this variant can lower a recognized reduction contract."""
        if self == GemmVariant.SCALED_GEMM:
            from .epilogue_capabilities import BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES

            return BLOCK_SCALED_GEMM_REDUCTION_CAPABILITIES.supports_contract(plan)
        if self == GemmVariant.GEMM:
            from .epilogue_capabilities import DENSE_GEMM_REDUCTION_CAPABILITIES

            return DENSE_GEMM_REDUCTION_CAPABILITIES.supports_contract(plan)
        return False


class NVUniversalGemmBenchmarkRequest(GPUDeviceBenchmarkMixin, BenchmarkRequest):
    """Benchmark request for NVIDIA Universal GEMM kernels."""

    def __init__(
        self,
        kernel_name: str,
        input_tensor_meta: TensorMeta | list[TensorMeta],
        output_tensor_meta: TensorMeta | list[TensorMeta],
        kernel,  # cutlass.operators.Operator object
        accumulator_type: torch.dtype,
        variant: GemmVariant,
        workspace_size: int = 0,
        scale_type_a: Any | None = None,
        scale_type_b: Any | None = None,
        swizzle_type_a: Any | None = None,
        swizzle_type_b: Any | None = None,
        swap_ab: bool = False,
        has_bias_epilogue: bool = False,
        has_output_scale: bool = False,
    ) -> None:
        super().__init__(kernel_name, input_tensor_meta, output_tensor_meta, ())
        self.kernel = kernel
        self.accumulator_type = accumulator_type
        self.has_bias_epilogue = has_bias_epilogue
        self.has_output_scale = has_output_scale
        self._workspace: torch.Tensor | None = None
        self._disk_fn_cache: dict = {}
        self.workspace_size = workspace_size
        self.variant = variant
        self.scale_type_a = scale_type_a
        self.scale_type_b = scale_type_b
        self.swizzle_type_a = swizzle_type_a
        self.swizzle_type_b = swizzle_type_b
        self.swap_ab = swap_ab
        input_dtype_b = (
            self.input_tensor_meta[1].dtype if len(self.input_tensor_meta) > 1 else None
        )
        self.cudagraph_unroll = nvgemm_cudagraph_unroll(
            variant == GemmVariant.SCALED_GEMM,
            self.input_tensor_meta[0].dtype,
            input_dtype_b,
            self.output_tensor_meta.sizes,
            scale_type_a,
            scale_type_b,
            allow_mixed_backend_unroll=has_output_scale,
        )
        from torch._inductor.utils import _is_only_autotune_backend

        self.cold_cache_benchmarking = (
            (_is_only_autotune_backend("NVGEMM") or has_output_scale)
            and is_nvfp4_problem(
                variant == GemmVariant.SCALED_GEMM,
                self.input_tensor_meta[0].dtype,
                input_dtype_b,
                scale_type_a,
                scale_type_b,
            )
            and nvgemm_cold_cache_shape(self.output_tensor_meta.sizes)
        )
        self.cudagraph_cold_cache_input_indices = (
            (1, 3) if self.cold_cache_benchmarking else ()
        )

    def benchmark(
        self,
        *input_tensors: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> float:
        """Benchmark the NVIDIA Universal GEMM kernel.

        Inputs are reconstructed because aliased views may be deduplicated by the
        autotuner. Grouped GEMM replaces random offsets with valid balanced values.
        """
        input_tensors = tuple(x.to_tensor() for x in self.input_tensor_meta)
        if self.variant == GemmVariant.GROUPED_GEMM:
            from torch._inductor.kernel.mm_grouped import (
                _create_balanced_grouped_mm_offsets,
            )

            offsets_meta = self.input_tensor_meta[-1]
            input_tensors = (
                *input_tensors[:-1],
                _create_balanced_grouped_mm_offsets(
                    self.input_tensor_meta[0].sizes[0],
                    offsets_meta.sizes[0],
                    16 // self.input_tensor_meta[0].dtype.itemsize,
                    offsets_meta.dtype,
                    offsets_meta.device,
                ),
            )
        if out is None:
            out = self.output_tensor_meta.to_tensor()

        from torch._dynamo.device_interface import get_interface_for_device

        device_interface = get_interface_for_device(input_tensors[0].device.type)
        with device_interface.device(input_tensors[0].device.index):  # type: ignore[attr-defined]
            return self._benchmark_on_current_device(input_tensors, out)

    def _benchmark_on_current_device(
        self,
        input_tensors: tuple[torch.Tensor, ...],
        out: torch.Tensor,
    ) -> float:
        fn = self.make_run_fn(*input_tensors, out=out)
        try:
            return self.benchmark_run_fn(fn, *input_tensors, out=out)
        finally:
            self.cleanup_run_fn()

    def make_run_fn(self, *input_tensors: torch.Tensor, out: torch.Tensor):
        """Create a function to run the NVIDIA Universal GEMM kernel."""
        from cutlass.operators.artifact import CompiledArtifact

        from torch._inductor.runtime.cutedsl_cache import disk_cache_get, disk_cache_set
        from torch._inductor.utils import _ensure_fp4_dtype_registered

        _ensure_fp4_dtype_registered()
        logical_m = out.shape[-2]

        if self.has_bias_epilogue:
            # Benchmark the real fused kernel (GEMM + bias-add epilogue). The
            # bias is the last input; the rest are the GEMM operands.
            return self._make_bias_run_fn(input_tensors, out)

        output_scale = None
        if self.has_output_scale:
            output_scale = input_tensors[-1]
            input_tensors = input_tensors[:-1]

        # swap_ab: transpose operands and write into a transposed view of `out`
        # (zero-copy). See _nvgemm_run for the full explanation.
        if self.swap_ab and len(input_tensors) >= 2:
            a, b = input_tensors[0], input_tensors[1]
            if len(input_tensors) >= 4:
                sa, sb = input_tensors[2], input_tensors[3]
                input_tensors = (b.t(), a.t(), sb, sa) + input_tensors[4:]
            else:
                input_tensors = (b.t(), a.t()) + input_tensors[2:]
            out = out.t()

        helper_kwargs: dict[str, Any] = {"logical_m": logical_m}
        if self.variant == GemmVariant.SCALED_GEMM:
            scale_mode_a, swizzle_mode_a, scale_mode_b, swizzle_mode_b = (
                _get_scaled_gemm_modes(
                    self.scale_type_a,
                    self.swizzle_type_a,
                    self.scale_type_b,
                    self.swizzle_type_b,
                )
            )
            helper_kwargs.update(
                {
                    "scale_mode_a": scale_mode_a,
                    "swizzle_mode_a": swizzle_mode_a,
                    "scale_mode_b": scale_mode_b,
                    "swizzle_mode_b": swizzle_mode_b,
                }
            )

        cache_key = _create_gemm_cache_key(input_tensors, out, logical_m=logical_m)
        dev_idx = input_tensors[0].device.index or 0
        kernel_name = self.kernel.metadata.operator_name
        disk_config_key = _make_disk_config_key(
            kernel_name,
            self.variant.name,
            self.accumulator_type,
            self.scale_type_a,
            self.scale_type_b,
            self.swizzle_type_a,
            self.swizzle_type_b,
        )

        def disk_fallback(kernel):
            compiled_fn = disk_cache_get(
                self._disk_fn_cache,
                kernel_name,
                disk_config_key,
                cache_key,
                dev_idx,
            )
            if compiled_fn is not None:
                compiled_fn = _rewrap_efc_compiled_obj(compiled_fn, kernel)
            if compiled_fn is not None:
                return CompiledArtifact(
                    compiled_fn, kernel, _current_target_sm(dev_idx)
                )
            return None

        artifact, args, kernel, was_compiled = _compile_nvgemm(
            self.variant.name,
            input_tensors,
            out,
            self.accumulator_type,
            kernel_obj=self.kernel,
            args_kwargs=helper_kwargs,
            output_scale=output_scale,
            fallback_fn=disk_fallback,
            cc=_current_target_sm(dev_idx).cc,
        )

        if was_compiled:
            obj = _unwrap_efc_compiled_obj(artifact.compiled_obj)
            disk_cache_set(
                self._disk_fn_cache,
                kernel_name,
                disk_config_key,
                cache_key,
                obj,
                dev_idx,
            )

        # Allocate workspace if needed
        if self.workspace_size > 0:
            self._workspace = torch.empty(
                self.workspace_size, device=out.device, dtype=torch.int8
            )
        else:
            self._workspace = None

        workspace = self._workspace

        def run_kernel():
            stream = torch.cuda.current_stream()
            kernel.run(
                args,
                artifact,
                stream=stream,
                workspace=workspace,
                assume_supported_args=True,
            )

        return run_kernel

    def _make_bias_run_fn(self, input_tensors, out):
        """Build a run fn for the fused GEMM + bias-add epilogue (addmm).

        Mirrors make_run_fn's disk caching but with the bias epilogue: the
        unwrap/rewrap machinery serializes the EFC artifact, so subprocess
        precompile (which writes the same key) hands off to the benchmark
        instead of recompiling serially.
        """
        from cutlass.operators.artifact import CompiledArtifact

        from torch._inductor.runtime.cutedsl_cache import disk_cache_get, disk_cache_set

        *gemm_tensors, bias = input_tensors
        gemm_tensors = tuple(gemm_tensors)
        epilogue_args = CuTeDSLEpilogueArguments(
            _NVGEMM_BIAS_ADD_EPILOGUE_SOURCE, bias=bias, D=out
        )

        kernel_name = self.kernel.metadata.operator_name
        cache_key = _create_gemm_cache_key(
            gemm_tensors,
            out,
            has_epilogue=True,
            aux_tensors=(bias,),
            epilogue_source=_NVGEMM_BIAS_ADD_EPILOGUE_FINGERPRINT,
            logical_m=out.shape[-2],
        )
        dev_idx = gemm_tensors[0].device.index or 0
        disk_config_key = _make_disk_config_key(
            kernel_name,
            self.variant.name,
            self.accumulator_type,
            self.scale_type_a,
            self.scale_type_b,
            self.swizzle_type_a,
            self.swizzle_type_b,
            _NVGEMM_BIAS_ADD_EPILOGUE_FINGERPRINT,
        )

        def disk_fallback(kernel):
            compiled_fn = disk_cache_get(
                self._disk_fn_cache, kernel_name, disk_config_key, cache_key, dev_idx
            )
            if compiled_fn is not None:
                compiled_fn = _rewrap_efc_compiled_obj(
                    compiled_fn, kernel, epilogue_args=epilogue_args
                )
            if compiled_fn is not None:
                return CompiledArtifact(
                    compiled_fn, kernel, _current_target_sm(dev_idx)
                )
            return None

        artifact, args, kernel, was_compiled = _compile_nvgemm(
            self.variant.name,
            gemm_tensors,
            out,
            self.accumulator_type,
            kernel_name=kernel_name,
            args_kwargs={"logical_m": out.shape[-2]},
            epilogue_args=epilogue_args,
            epilogue_source=_NVGEMM_BIAS_ADD_EPILOGUE_FINGERPRINT,
            fallback_fn=disk_fallback,
            base_kernel=self.kernel,
            cc=_current_target_sm(dev_idx).cc,
        )

        if was_compiled:
            disk_cache_set(
                self._disk_fn_cache,
                kernel_name,
                disk_config_key,
                cache_key,
                _unwrap_efc_compiled_obj(artifact.compiled_obj),
                dev_idx,
            )

        if self.workspace_size > 0:
            self._workspace = torch.empty(
                self.workspace_size, device=out.device, dtype=torch.int8
            )
        else:
            self._workspace = None
        workspace = self._workspace

        def run_kernel():
            kernel.run(
                args,
                artifact,
                stream=torch.cuda.current_stream(),
                workspace=workspace,
                assume_supported_args=True,
            )

        return run_kernel

    def precompile(self):
        input_tensors = tuple(x.to_tensor() for x in self.input_tensor_meta)
        out = self.output_tensor_meta.to_tensor()
        self.make_run_fn(*input_tensors, out=out)
        self.cleanup_run_fn()

    def cleanup_run_fn(self) -> None:
        self._workspace = None


# Note: [NVGEMM dynamic shapes]
#
# A kernel is usable only if its correctness requirements hold: operand
# contiguity and extent/stride divisibility and variant-specific launch
# requirements (non-empty sizes, aligned pointer offsets, 32-bit indexing and,
# with symbolic shapes, an audited provider launch contract). Each candidate
# kernel has its own requirements (from its metadata, tile and cluster shape).
# Scaled kernels also require exact scale counts and a single narrow N tile;
# grouped kernels require one offset per group.
# They are symbolic predicates, listed once by _guarded_requirements(), and
# evaluated in two phases. Guards are installed only if an NVGEMM kernel wins
# autotuning, and only for that kernel's requirements; losing NVGEMM candidates,
# and NVGEMM entirely when another backend wins, install none:
#
# 1. Consider, during lowering, for every candidate:
#    _check_guarded_requirements(install_guards=False) evaluates each predicate
#    with guard_or_false under shape_env.suppress_guards(): the same evaluation
#    as the commit, but nothing is recorded. Backed predicates use their hints;
#    an unbacked predicate needs a static proof, otherwise the candidate is
#    declined.
# 2. Commit, in output_node() of the selected kernel only (during lowering, or
#    in scheduling for deferred selection):
#    _check_guarded_requirements(install_guards=True) evaluates each predicate
#    with guard_or_false, installing guards. A predicate that cannot be
#    established fails compilation. Speculative benchmark codegen passes
#    install_guards=False.
#
# A frozen ShapeEnv records no new guards; guard_or_false would return the
# hint-based answer and drop the guard. Dynamo freezes the ShapeEnv only after
# the backend returns. With dynamic shapes AOTAutograd normally compiles the
# backward right after the forward, inside the backend, so both graphs use the
# unfrozen path. The backward is compiled lazily on the frozen ShapeEnv only
# when it saves no SymInts or its eager compile failed. Both phases then accept
# only statically known predicates (guards from the forward are facts by then),
# so a candidate that passes phase 1 always passes phase 2. This assumes the
# ShapeEnv does not freeze between the two phases; if it ever does, phase 2
# fails with an error saying so. (freeze_runtime_asserts() after lowering the
# forward is unrelated: it stops new runtime asserts, not guards.)
#
# Optimization hints never establish a requirement. They only drive
# non-guarding choices among valid candidates: kernel discovery heuristics,
# ranking, and the inputs autotuning benchmarks.


class NVUniversalGemmCaller(ChoiceCaller):
    """
    ChoiceCaller for NVIDIA Universal GEMM kernels.

    Wraps a cutlass.operators kernel and integrates with Inductor's autotuning.
    """

    index_counter = itertools.count()
    # Whether the ShapeEnv was frozen when this candidate was last considered.
    _considered_frozen: bool | None = None

    def __init__(
        self,
        name: str,
        input_nodes: list[Buffer],
        layout: Layout,
        kernel,  # cutlass.operators.Operator object
        accumulator_type: torch.dtype,
        variant: GemmVariant,
        workspace_size: int = 0,
        scale_type_a: Any | None = None,
        scale_type_b: Any | None = None,
        swizzle_type_a: Any | None = None,
        swizzle_type_b: Any | None = None,
        supports_epilogue_fusion: bool = False,
        swap_ab: bool = False,
        kernel_layout: Layout | None = None,
        bias_node: Buffer | None = None,
        output_scale_node: Buffer | None = None,
    ) -> None:
        super().__init__(
            name=name,
            input_nodes=input_nodes,
            layout=layout,
            description=f"{variant.op_name} {kernel.metadata.operator_name}"
            + (" swap_ab" if swap_ab else "")
            + (" bias" if bias_node is not None else ""),
        )
        self.kernel = kernel
        self.accumulator_type = accumulator_type
        self.workspace_size = workspace_size
        self.variant = variant
        self.scale_type_a = scale_type_a
        self.scale_type_b = scale_type_b
        self.swizzle_type_a = swizzle_type_a
        self.swizzle_type_b = swizzle_type_b
        self.supports_epilogue_fusion = supports_epilogue_fusion
        self.swap_ab = swap_ab
        self.bias_node = bias_node
        self.output_scale_node = output_scale_node
        self._kernel_layout = kernel_layout or layout
        self._cached_output_node: TensorBox | None = None

        output_buffer = Buffer(name=f"{variant.op_name}_out", layout=layout)

        self.bmreq = NVUniversalGemmBenchmarkRequest(
            kernel_name=name,
            input_tensor_meta=TensorMeta.from_irnodes(input_nodes),
            output_tensor_meta=TensorMeta.from_irnodes(output_buffer),
            kernel=kernel,
            accumulator_type=accumulator_type,
            workspace_size=workspace_size,
            variant=variant,
            scale_type_a=scale_type_a,
            scale_type_b=scale_type_b,
            swizzle_type_a=swizzle_type_a,
            swizzle_type_b=swizzle_type_b,
            swap_ab=swap_ab,
            has_bias_epilogue=bias_node is not None,
            has_output_scale=output_scale_node is not None,
        )

    def __str__(self) -> str:
        return f"NVUniversalGemmCaller({self.kernel.metadata.operator_name})"

    def precompile(self):
        self.bmreq.precompile()

    def benchmark(self, *args, out) -> float:
        self.bmreq.benchmark_with_cudagraphs = self._benchmark_with_cudagraphs
        return self.bmreq.benchmark(*args, out=out)

    @staticmethod
    def _tensor_constraint_checks(size, stride, constraint, dtype=None, offset=0):
        """Yield physical layout requirements; reject unsupported metadata with ValueError."""
        rank = len(stride)
        if rank == 0 or len(size) != rank:
            raise ValueError("NVGEMM operand constraint has incompatible rank")
        if dtype is not None:
            # Inductor guarantees only 16-byte alignment for buffer bases.
            if constraint.ptr_alignment_bytes > 16:
                raise ValueError("NVGEMM operand requires unsupported base alignment")
            yield (
                sympy.Eq(
                    sympy.Mod(
                        offset * get_dtype_size(dtype),
                        constraint.ptr_alignment_bytes,
                    ),
                    0,
                ),
                "NVGEMM operand pointer violates alignment",
            )
        expected = constraint.stride
        divisor = constraint.divisibility
        if dtype == torch.float4_e2m1fn_x2:
            # Convert logical FP4 divisibility to packed tensor elements.
            divisor //= math.gcd(divisor, 2)
        if expected is None:
            for dim, step in enumerate(stride):
                yield (
                    sympy.Or(
                        sympy.Eq(size[dim], 1),
                        sympy.Eq(step, math.prod(size[dim + 1 :])),
                    ),
                    "NVGEMM flat operand is not contiguous",
                )
            yield (
                sympy.Eq(sympy.Mod(math.prod(size), divisor), 0),
                "NVGEMM flat operand element count violates alignment",
            )
            return
        if len(expected) not in (rank, rank + 1):
            raise ValueError("NVGEMM operand constraint has incompatible rank")
        expected = expected[-rank:]
        if 1 not in expected:
            raise ValueError("NVGEMM operand constraint has no contiguous mode")
        major = expected.index(1)
        yield sympy.Eq(stride[major], 1), "NVGEMM operand is not contiguous"
        if divisor > 1:
            yield (
                sympy.Eq(sympy.Mod(size[major], divisor), 0),
                "NVGEMM operand extent violates alignment",
            )
            for dim, step in enumerate(stride):
                if dim != major:
                    yield (
                        sympy.Eq(sympy.Mod(step, divisor), 0),
                        "NVGEMM operand stride violates alignment",
                    )

    def _operand_constraints(self):
        """Yield physical (size, stride, constraint, dtype, offset), honoring swap_ab."""
        operands = self.kernel.metadata.operands
        if self.variant == GemmVariant.GROUPED_GEMM:
            nodes = [
                (self.input_nodes[0], operands.A, False),
                (self.input_nodes[1], operands.B, False),
                (self.input_nodes[2], operands.offsets, False),
            ]
        else:
            a_idx, b_idx = (1, 0) if self.swap_ab else (0, 1)
            scaled = self.variant == GemmVariant.SCALED_GEMM
            nodes = [
                (
                    self.input_nodes[a_idx],
                    operands.A.quantized if scaled else operands.A,
                    self.swap_ab,
                ),
                (
                    self.input_nodes[b_idx],
                    operands.B.quantized if scaled else operands.B,
                    self.swap_ab,
                ),
            ]
            if scaled:
                scale_a, scale_b = (3, 2) if self.swap_ab else (2, 3)
                nodes.extend(
                    [
                        (self.input_nodes[scale_a], operands.A.scale, False),
                        (self.input_nodes[scale_b], operands.B.scale, False),
                    ]
                )
        for node, constraint, transpose in nodes:
            if (
                constraint.ptr_alignment_bytes >= 16
                and node.get_name() in V.graph.unaligned_buffers
            ):
                raise ValueError("NVGEMM operand base pointer violates alignment")
            size, stride = list(node.get_size()), list(node.get_stride())
            if transpose:
                size[-2:] = reversed(size[-2:])
                stride[-2:] = reversed(stride[-2:])
            yield size, stride, constraint, node.get_dtype(), node.get_layout().offset
        yield (
            self._kernel_layout.size,
            self._kernel_layout.stride,
            operands.out,
            self._kernel_layout.dtype,
            self._kernel_layout.offset,
        )

    def _kernel_launch_checks(self):
        """Launch requirements shared by dense, block-scaled and grouped GEMM."""
        from cutlass.operators.providers.cutedsl.gemm.sm100_contiguous_offset_2d3d_dense_gemm import (
            ContiguousOffset2D3DGemmDenseOperator,
        )
        from cutlass.operators.providers.cutedsl.gemm.sm100_dense_blockscaled_static_persistent import (
            PersistentDenseBlockScaledGemmOperator,
        )
        from cutlass.operators.providers.cutedsl.gemm.sm100_persistent import (
            PersistentDenseGemmOperator,
        )

        from torch._inductor.kernel.vendored_templates.cutedsl.wrappers.dense_blockscaled_gemm_kernel import (
            VendoredDenseBlockScaledGemmEFC,
            VendoredDenseBlockScaledGemmKernel,
        )
        from torch._inductor.kernel.vendored_templates.cutedsl.wrappers.dense_gemm_efc_kernel import (
            VendoredDenseGemmEFCOperator,
        )

        geometry = list(self._operand_constraints())
        for _, _, constraint, dtype, offset in (geometry[0], geometry[1], geometry[-1]):
            if constraint.ptr_alignment_bytes < 16:
                yield (
                    sympy.Eq(sympy.Mod(offset * get_dtype_size(dtype), 16), 0),
                    "NVGEMM matrix pointer violates TMA alignment",
                )
        a_size, b_size = geometry[0][0], geometry[1][0]
        out_size = self._kernel_layout.size
        m, n = out_size[-2:]
        k = a_size[-1]
        if geometry[0][3] == torch.float4_e2m1fn_x2:
            k *= 2
        batch = sympy_product(out_size[:-2])
        groups = b_size[0] if self.variant == GemmVariant.GROUPED_GEMM else 1
        yield (
            sympy.And(*(sympy.Gt(dim, 0) for dim in (*out_size, k, groups))),
            "NVGEMM requires a nonempty problem",
        )
        int32_max = torch.iinfo(torch.int32).max
        for size, stride, _, _, _ in geometry:
            yield (
                sympy.And(
                    *(sympy.Le(dim, int32_max) for dim in size),
                    *(sympy.Ge(step, 0) for step in stride),
                    sympy.Le(
                        sum(
                            (dim - 1) * step
                            for dim, step in zip(size, stride, strict=True)
                        ),
                        int32_max,
                    ),
                ),
                "NVGEMM operand geometry exceeds its indexing range",
            )
        if self.variant == GemmVariant.SCALED_GEMM:
            yield from self._scaled_launch_checks(m, n, k, batch)
        elif self.variant == GemmVariant.GROUPED_GEMM:
            # Offset values rely on _grouped_mm's nondecreasing, final-M contract.
            yield (
                sympy.Eq(sympy_product(geometry[2][0]), groups),
                "NVGEMM grouped offsets must match the group count",
            )
        symbolic = any(
            getattr(value, "free_symbols", ())
            for size, stride, _, _, offset in geometry
            for value in (*size, *stride, offset)
        )
        providers = {
            GemmVariant.GEMM: (
                PersistentDenseGemmOperator,
                VendoredDenseGemmEFCOperator,
            ),
            GemmVariant.SCALED_GEMM: (
                PersistentDenseBlockScaledGemmOperator,
                VendoredDenseBlockScaledGemmKernel,
                VendoredDenseBlockScaledGemmEFC,
            ),
            GemmVariant.GROUPED_GEMM: (ContiguousOffset2D3DGemmDenseOperator,),
        }
        audited = type(self.kernel) in providers[self.variant]
        clc = audited and getattr(self.kernel.impl, "use_clc_dynamic_scheduler", False)
        if symbolic:
            # supports() only saw hinted examples and runtime launches skip it
            # (assume_supported_args), so only providers whose launch contract is
            # modeled here are allowed. In particular preferred-cluster can floor
            # the fallback grid to zero, and a workspace derived from a concrete
            # example is not a bound.
            if not audited or self.workspace_size != 0:
                raise ValueError("NVGEMM provider has no symbolic launch contract")
        elif not clc:
            # With static shapes supports() saw the real sizes, and the static
            # scheduler's grid is capped by occupancy.
            return
        design = self.kernel.metadata.design
        tile_m, tile_n = design.tile_shape[:2]
        cluster_m, cluster_n = design.cluster_shape[:2]
        use_2cta = getattr(self.kernel.impl, "use_2cta_instrs", design.use_2cta_mma)
        cta_m = tile_m // (2 if use_2cta else 1)
        clusters_m = FloorDiv(m + cta_m * cluster_m - 1, cta_m * cluster_m)
        clusters_n = FloorDiv(n + tile_n * cluster_n - 1, tile_n * cluster_n)
        # Each grouped problem may introduce another partially filled M cluster.
        if self.variant == GemmVariant.GROUPED_GEMM:
            clusters_m += groups
        clusters = clusters_m * clusters_n * batch
        # The CLC scheduler launches the tile grid directly: x = M CTAs and
        # y = N CTAs, each rounded up to the cluster shape, and z = batch.
        # supports() does not check this, even for static shapes. Symbolic shapes
        # apply it to every audited provider, since the grid layout of other
        # SDK versions is unverified. CUDA allows x < 2**31, y and z <= 65535.
        yield (
            sympy.And(
                sympy.Le(clusters_m * cluster_m, int32_max),
                sympy.Le(clusters_n * cluster_n, 65535),
                sympy.Le(batch, 65535),
            ),
            "NVGEMM launch grid exceeds CUDA grid limits",
        )
        if not symbolic:
            return
        # The persistent tile scheduler indexes clusters with signed 32-bit math.
        yield (
            sympy.Le(clusters * cluster_m * cluster_n, int32_max),
            "NVGEMM tiled problem exceeds its indexing range",
        )
        if clc:
            # CLC can flatten the cluster count into CUDA's grid-z dimension.
            yield (
                sympy.Le(clusters, 65535),
                "NVGEMM CLC problem exceeds CUDA grid capacity",
            )

    def _scaled_launch_checks(self, m, n, k, batch):
        from cutlass.operators import ScaleMode, ScaleSwizzleMode

        modes = _get_scaled_gemm_modes(
            self.scale_type_a,
            self.swizzle_type_a,
            self.scale_type_b,
            self.swizzle_type_b,
        )
        scale_indices = (3, 2) if self.swap_ab else (2, 3)
        for outer, index, mode, swizzle in (
            (m, scale_indices[0], modes[0], modes[1]),
            (n, scale_indices[1], modes[2], modes[3]),
        ):
            k_blocks = FloorDiv(k + ScaleMode.numel(mode) - 1, ScaleMode.numel(mode))
            if swizzle == ScaleSwizzleMode.Swizzle32x4x4:
                outer = FloorDiv(outer + 127, 128) * 128
                k_blocks = FloorDiv(k_blocks + 3, 4) * 4
            yield (
                sympy.Eq(
                    sympy_product(self.input_nodes[index].get_size()),
                    batch * outer * k_blocks,
                ),
                "NVGEMM scale element count does not match the logical operand",
            )

    def _guarded_requirements(self):
        """Correctness requirements; the selected kernel installs guards for them.

        Per-operand layout requirements from the kernel metadata come from
        _tensor_constraint_checks(); variant-specific launch requirements come from
        _kernel_launch_checks(). See Note: [NVGEMM dynamic shapes]
        """
        for geometry in self._operand_constraints():
            yield from self._tensor_constraint_checks(*geometry)
        if self.variant == GemmVariant.SCALED_GEMM:
            tile_n = self.kernel.metadata.design.tile_shape[1]
            if tile_n < 64:
                # supports() checked the hint; runtime N must also fit one tile.
                yield (
                    sympy.Le(self._kernel_layout.size[-1], tile_n),
                    "NVGEMM narrow kernel requires a single N tile",
                )
        yield from self._kernel_launch_checks()

    def _check_guarded_requirements(self, *, install_guards: bool) -> bool:
        """Check correctness requirements with guard_or_false.

        install_guards=False: considering a candidate; guards are suppressed.
        install_guards=True: the selected kernel; establishes each requirement or
        fails. A frozen ShapeEnv cannot record guards, so both modes then accept only
        static proofs. See Note: [NVGEMM dynamic shapes]
        """
        sizevars = V.graph.sizevars
        shape_env = sizevars.shape_env
        if shape_env.frozen:
            evaluate = sizevars.statically_known_true
        else:
            evaluate = sizevars.guard_or_false
        suppress = (
            contextlib.nullcontext() if install_guards else shape_env.suppress_guards()
        )

        if not install_guards:
            self._considered_frozen = shape_env.frozen
        try:
            with suppress:
                for condition, message in self._guarded_requirements():
                    if not evaluate(condition):
                        if install_guards:
                            if shape_env.frozen and self._considered_frozen is False:
                                message += (
                                    "; the candidate was considered before the ShapeEnv"
                                    " froze, so this requirement could no longer be"
                                    " guarded. See Note: [NVGEMM dynamic shapes]"
                                )
                            raise AssertionError(message)
                        return False
        except ValueError:
            if install_guards:
                raise
            return False
        return True

    def output_node(self, *, install_guards: bool = True) -> TensorBox:
        from torch._inductor.ir import NVUniversalGemmBuffer

        if install_guards:
            self._check_guarded_requirements(install_guards=True)

        # Without memoization, each call registers a new buffer (via
        # TemplateBuffer.__init__ → V.graph.register_buffer), leaking orphan
        # buffers into the graph's name tables during EFC benchmarking.
        #
        # But a buffer registered during a benchmark sub-context can have its
        # name freed when that context rolls back `V.graph.buffers` (names are
        # `buf{len(buffers)}`, so a freed slot is reused). A stale cached buffer
        # then collides with a fresh buffer that reused its name, corrupting
        # finalize_multi_template_buffers. Drop the cache entry in that case and
        # rebuild a properly-registered buffer.
        if self._cached_output_node is not None:
            # pyrefly: ignore [missing-attribute]
            cached_buffer = self._cached_output_node.data.data
            cached_name = cached_buffer.get_name()
            if V.graph.name_to_buffer.get(cached_name) is cached_buffer:
                return self._cached_output_node
            self._cached_output_node = None

        # For swap_ab, use the original (M, N) layout so the scheduler and
        # downstream IR see the expected shape. The runtime handles the
        # transpose internally via a temp buffer in _nvgemm_run.
        buffer = NVUniversalGemmBuffer(
            layout=self.layout,
            inputs=self.input_nodes,
            kernel=self.kernel,
            accumulator_type=self.accumulator_type,
            workspace_size=self.workspace_size,
            variant=self.variant,
            scale_type_a=self.scale_type_a,
            scale_type_b=self.scale_type_b,
            swizzle_type_a=self.swizzle_type_a,
            swizzle_type_b=self.swizzle_type_b,
            supports_epilogue_fusion=self.supports_epilogue_fusion,
            swap_ab=self.swap_ab,
            bias_node=self.bias_node,
            output_scale_node=self.output_scale_node,
        )
        if "ktc" in self.annotations:
            buffer.annotations["ktc"] = self.annotations["ktc"]

        self._cached_output_node = TensorBox.create(buffer)
        return self._cached_output_node

    def supports_reduction_epilogue(self, epilogue: ReductionEpilogue) -> bool:
        from .nv_universal_gemm_scheduling import NVUniversalGemmScheduling

        min_tile_shape = epilogue.nvgemm_min_tile_shape
        return (
            self.supports_epilogue_fusion
            and min_tile_shape is not None
            and NVUniversalGemmScheduling._choice_fits_reduction(self, min_tile_shape)
        )

    def call_name(self) -> str:
        return self.name

    def to_callable(self):
        return self.bmreq.make_run_fn

    def kernel_hash_key(self) -> str:
        # `select_algorithm` uses this as a precompile dedup key. Two callers
        # wrapping the same physical kernel name but with different accumulator/
        # scale/swizzle types produce distinct compiled artifacts; collapsing
        # them here would silently drop the second from autotuning.
        return "_".join(
            str(x)
            for x in (
                self.variant.op_name,
                self.kernel.metadata.operator_name,
                self.accumulator_type,
                self.scale_type_a,
                self.scale_type_b,
                self.swizzle_type_a,
                self.swizzle_type_b,
                "swap_ab" if self.swap_ab else "",
                "output_scale" if self.output_scale_node is not None else "",
            )
        )

    def hash_key(self) -> str:
        """Include the benchmark policy in persistent timing cache identity."""
        benchmark_policy = (
            "required"
            if self._benchmark_with_cudagraphs
            else "auto"
            if self.bmreq.config_cudagraph_benchmarking
            else "off"
        )
        use_cudagraphs = benchmark_policy != "off"
        return "_".join(
            (
                self.kernel_hash_key(),
                f"cudagraph={benchmark_policy}",
                f"unroll={self.bmreq.cudagraph_unroll if use_cudagraphs else 1}",
                "cold_cache="
                f"{int(use_cudagraphs and self.bmreq.cold_cache_benchmarking)}",
            )
        )

    def info_dict(self) -> dict[str, Any]:
        info = {
            "name": self.name,
            "backend": self.variant.op_name,
            "kernel_name": self.kernel.metadata.operator_name,
        }
        if self.swap_ab:
            info["swap_ab"] = True
        return info

    def get_make_kernel_render(self):
        """Create the callable that renders this NVGEMM choice."""
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            NVUniversalGemmKernel,
        )
        from torch._inductor.utils import Placeholder

        kernel_impl = getattr(self.kernel, "impl", None)
        kernel_metadata = {
            "kernel_name": self.kernel.metadata.operator_name,
            "min_cc": self.kernel.designed_for_min_cc,
            "supports_output_scale": getattr(
                self.kernel, "supports_output_scale", False
            ),
            "use_prefetch": getattr(
                kernel_impl,
                "use_prefetch",
                getattr(self.kernel.metadata.design, "use_prefetch", False),
            ),
            "use_pdl": kernel_uses_pdl(self.kernel),
            "output_dtype": self.layout.dtype,
        }
        accumulator_type = self.accumulator_type
        workspace_size = self.workspace_size
        variant = self.variant
        scale_type_a = self.scale_type_a
        scale_type_b = self.scale_type_b
        swizzle_type_a = self.swizzle_type_a
        swizzle_type_b = self.swizzle_type_b
        input_nodes = self.input_nodes
        swap_ab = self.swap_ab
        has_bias = self.bias_node is not None
        has_output_scale = self.output_scale_node is not None

        def make_kernel_render(
            out_node,
            hint_override=None,
            epilogue: GemmEpiloguePlan | None = None,
            local_reduce=None,
        ):
            from torch._inductor.ir import StorageBox, TensorBox

            processed_inputs = []
            for inp in input_nodes:
                if isinstance(inp, TensorBox):
                    inp = inp.data
                if isinstance(inp, StorageBox):
                    inp = inp.data
                processed_inputs.append(inp)

            output_scale_node = None
            if has_output_scale:
                output_scale_node = processed_inputs[-1]
                processed_inputs = processed_inputs[:-1]

            # A baked bias is the last input, consumed by the epilogue rather
            # than as a GEMM operand.
            bias_node = None
            if has_bias:
                bias_node = processed_inputs[-1]
                processed_inputs = processed_inputs[:-1]

            kernel_name = str(Placeholder.KERNEL_NAME)

            render_kernel = NVUniversalGemmKernel(
                kernel_name=kernel_name,
                # pyrefly: ignore [bad-argument-type]
                input_nodes=processed_inputs,
                output_node=out_node,
                kernel_metadata=kernel_metadata,
                accumulator_type=accumulator_type,
                workspace_size=workspace_size,
                variant=variant,
                scale_type_a=scale_type_a,
                scale_type_b=scale_type_b,
                swizzle_type_a=swizzle_type_a,
                swizzle_type_b=swizzle_type_b,
                epilogue=epilogue,
                local_reduce=local_reduce,
                swap_ab=swap_ab,
                # pyrefly: ignore [bad-argument-type]
                bias_node=bias_node,
                # pyrefly: ignore [bad-argument-type]
                output_scale_node=output_scale_node,
            )

            def render():
                return render_kernel.render()

            return render_kernel, render

        return make_kernel_render


def _create_dummy_tensor_from_layout(
    layout: Layout, dtype_override: torch.dtype | None = None
) -> torch.Tensor | None:
    """
    Create a FakeTensor from a Layout for kernel filtering.

    Prefer optimization-hinted concrete metadata for symbolic layouts, then
    fall back to Layout.get_example(). Neither path allocates real CUDA memory.
    """
    try:
        size = V.graph.sizevars.optimization_hints(layout.size)
        stride = V.graph.sizevars.optimization_hints(layout.stride)
        with V.fake_mode:
            return torch.empty_strided(
                size,
                stride,
                dtype=dtype_override or layout.dtype,
                device=layout.device,
            )
    except Exception:
        try:
            result = layout.get_example()
            if dtype_override is not None and result.dtype != dtype_override:
                result = result.view(dtype_override)
            return result
        except Exception:
            # Capability filtering is optional; an unusable representative
            # tensor must not abort lowering.
            return None


_TILE_RE = re.compile(r"tile(\d+)x\d+x\d+")


def _include_efc_kernels_only(metadata) -> bool:
    """Filter to include only EFC (Epilogue Fusion Compatible) kernels.

    Excludes tile_M=64 EFC kernels: cutlass.operators has a broadcast bug in the
    epilogue thread operation for aux-tensor inputs with tile_M=64, and we
    don't yet know at autotune time whether fusion will consume aux tensors.
    Non-EFC kernels still cover tile_M=64, so plain GEMM autotune is unaffected.

    Strictly requires the kernel name to encode tile dims; if cutlass.operators ever
    changes the naming scheme, this raises rather than silently letting the
    broken tile_M=64 kernels through.
    """
    if "EFC" not in metadata.operator_class.__name__:
        return False
    match = _TILE_RE.search(metadata.operator_name)
    if match is None:
        raise RuntimeError(
            f"NVGEMM EFC kernel name does not match expected tile pattern "
            f"'tileMxNxK': {metadata.operator_name}. The tile_M=64 broadcast "
            f"workaround in _include_efc_kernels_only depends on this naming "
            f"convention; update the regex or move to metadata-based filtering."
        )
    return int(match.group(1)) >= 128


def _exclude_efc_kernels(metadata) -> bool:
    """Filter to exclude EFC kernels (for non-epilogue cases)."""
    return "EFC" not in metadata.operator_class.__name__


def _select_grouped_gemm_kernels(kernels: list[Any], max_configs: int) -> list[Any]:
    """Select grouped autotune candidates across tile and cluster shapes."""
    if max_configs <= 0:
        return []
    if len(kernels) <= max_configs:
        return kernels

    two_cta_kernels = [
        kernel for kernel in kernels if kernel.metadata.design.use_2cta_mma
    ]
    if not two_cta_kernels:
        return kernels[:max_configs]

    one_cta_by_tile: dict[tuple[int, ...], Any] = {}
    for kernel in kernels:
        if kernel.metadata.design.use_2cta_mma:
            continue
        tile_shape = tuple(kernel.metadata.design.tile_shape)
        one_cta_by_tile.setdefault(tile_shape, kernel)
    one_cta_kernels = list(one_cta_by_tile.values())[: max(max_configs - 1, 0)]
    two_cta_limit = max_configs - len(one_cta_kernels)

    kernels_by_tile: dict[tuple[int, ...], list[Any]] = {}
    for kernel in two_cta_kernels:
        tile_shape = tuple(kernel.metadata.design.tile_shape)
        kernels_by_tile.setdefault(tile_shape, []).append(kernel)

    for tile_kernels in kernels_by_tile.values():
        tile_kernels.sort(
            key=lambda kernel: (
                kernel.metadata.design.cluster_shape[1] != 1,
                kernel.metadata.design.cluster_shape[1],
                kernel.metadata.design.cluster_shape[0],
            )
        )

    selected: list[Any] = []
    for index in range(max(map(len, kernels_by_tile.values()))):
        for tile_kernels in kernels_by_tile.values():
            if index >= len(tile_kernels):
                continue
            kernel = tile_kernels[index]
            selected.append(kernel)
            if len(selected) == two_cta_limit:
                break
        if len(selected) == two_cta_limit:
            break

    selected.extend(one_cta_kernels)
    if len(selected) == max_configs:
        return selected

    for kernel in kernels:
        if kernel.metadata.design.use_2cta_mma or any(
            kernel is selected_kernel for selected_kernel in one_cta_kernels
        ):
            continue
        selected.append(kernel)
        if len(selected) == max_configs:
            break
    return selected


def _add_nv_gemm_choices_impl(
    choices: list[ChoiceCaller],
    layout: Layout,
    input_nodes: list[Buffer],
    variant: GemmVariant,
    accumulator_type: torch.dtype,
    mm_inputs: MMKernelInputs | None = None,
    scale_type_a: Any | None = None,
    scale_type_b: Any | None = None,
    swizzle_type_a: Any | None = None,
    swizzle_type_b: Any | None = None,
    swap_ab: bool = False,
    kernel_layout: Layout | None = None,
    bias_node: Buffer | None = None,
    output_scale_node: Buffer | None = None,
) -> None:
    """
    Unified implementation for adding NVIDIA Universal GEMM choices.

    Args:
        choices: List to append ChoiceCaller objects to
        layout: Output layout
        input_nodes: GEMM operand nodes (A, B)
        variant: The GEMM variant (determines behavior)
        accumulator_type: Accumulator dtype
        mm_inputs: Optional MMKernelInputs for heuristics
        scale_type_a: ScalingType for A (required for SCALED_GEMM)
        scale_type_b: ScalingType for B (required for SCALED_GEMM)
        swizzle_type_a: SwizzleType for A (required for SCALED_GEMM)
        swizzle_type_b: SwizzleType for B (required for SCALED_GEMM)
        bias_node: Optional addmm bias, consumed as a fixed bias-add epilogue.
            Requires EFC kernels; only these are considered when set.
    """
    from torch._inductor.utils import _ensure_fp4_dtype_registered

    _ensure_fp4_dtype_registered()

    from torch._inductor.codegen.nv_universal_gemm.kernel_cache import (
        partition_compatible_kernels,
    )

    # Create dummy tensors for cutlass.operators's supports() checks.
    # Pass node dtype to handle FP4 ReinterpretView (uint8 storage viewed as float4_e2m1fn_x2).
    dummy_tensors = [
        _create_dummy_tensor_from_layout(
            node.get_layout(), dtype_override=node.get_dtype()
        )
        for node in input_nodes
    ]

    if swap_ab and len(dummy_tensors) >= 2:
        # swap_ab: transpose mat_a/mat_b dummies (and swap scales when scaled).
        # Original: dummy[0]=mat_a(M,K) row, dummy[1]=mat_b(K,N) col
        # Swap: new_A=mat_b.t()=(N,K) row, new_B=mat_a.t()=(K,M) col
        d_a, d_b = dummy_tensors[0], dummy_tensors[1]
        if d_a is not None and d_b is not None:
            if len(dummy_tensors) >= 4:
                # scaled: new_scale_a=scale_b, new_scale_b=scale_a
                d_sa, d_sb = dummy_tensors[2], dummy_tensors[3]
                dummy_tensors = [d_b.t(), d_a.t(), d_sb, d_sa] + dummy_tensors[4:]
            else:
                dummy_tensors = [d_b.t(), d_a.t()] + dummy_tensors[2:]

    effective_layout = kernel_layout if kernel_layout is not None else layout
    out_tensor = _create_dummy_tensor_from_layout(effective_layout)

    if any(t is None for t in dummy_tensors) or out_tensor is None:
        log.debug("Failed to create dummy tensors for %s", variant.op_name)
        return

    helper_kwargs: dict[str, Any] = {"logical_m": layout.size[-2]}
    if variant == GemmVariant.SCALED_GEMM:
        try:
            scale_mode_a, swizzle_mode_a, scale_mode_b, swizzle_mode_b = (
                _get_scaled_gemm_modes(
                    scale_type_a,
                    swizzle_type_a,
                    scale_type_b,
                    swizzle_type_b,
                )
            )
        except NotImplementedError:
            return
        helper_kwargs.update(
            {
                "scale_mode_a": scale_mode_a,
                "swizzle_mode_a": swizzle_mode_a,
                "scale_mode_b": scale_mode_b,
                "swizzle_mode_b": swizzle_mode_b,
            }
        )

    args = _create_gemm_arguments(
        variant.name,
        tuple(dummy_tensors),
        out_tensor,
        accumulator_type,
        **helper_kwargs,
    )

    cc = get_cuda_arch()
    if cc is None:
        log.debug("Failed to get CUDA arch")
        return
    cc_int = int(cc)

    def _classify(metadata) -> int:
        if _include_efc_kernels_only(metadata):
            return 1  # efc bucket (with tile_M >= 128)
        if _exclude_efc_kernels(metadata):
            return 0  # non-efc bucket
        # NOTE: tile_M < 128 EFC kernels are dropped due to a cutlass.operators
        # broadcast bug. Tracking: https://github.com/pytorch/pytorch/issues/181901
        return -1

    # A baked bias-add requires an epilogue-fusion-capable (EFC) kernel, so
    # scan only EFC kernels -- skips supports() on the far larger non-EFC set.
    # Dense and grouped GEMM share argument-based discovery. Scaled operands
    # need provider enumeration because the argument query misses valid designs.
    candidate_source: Literal["args", "scaled"] = (
        "scaled" if variant == GemmVariant.SCALED_GEMM else "args"
    )
    is_nvfp4 = False
    # PDL is enabled only through the measured NVFP4 shape policy below. Do
    # not let the global generation default leak into other scaled formats.
    scaled_use_pdl = False
    if mm_inputs is not None:
        input_dtype_a = mm_inputs.dtype(mm_inputs._mat1_idx)
        input_dtype_b = mm_inputs.dtype(mm_inputs._mat2_idx)
        is_nvfp4 = is_nvfp4_problem(
            variant == GemmVariant.SCALED_GEMM,
            input_dtype_a,
            input_dtype_b,
            scale_type_a,
            scale_type_b,
        )
        problem_m, problem_n, problem_k = mm_inputs.mnk_hinted()
        logical_m = problem_n if swap_ab else problem_m
        logical_n = problem_m if swap_ab else problem_n
        if is_nvfp4:
            scaled_use_pdl = use_nvfp4_pdl(logical_m, logical_n, problem_k)

    non_efc_kernels, efc_kernels = partition_compatible_kernels(
        args,
        cc_int,
        _classify,
        num_buckets=2,
        efc_only=bias_node is not None,
        candidate_source=candidate_source,
        classifier_key="nvgemm_efc_partition_v1",
        scaled_use_pdl=scaled_use_pdl,
    )

    def supported_alignment(kernel):
        operands = kernel.metadata.operands
        constraints = [operands.A, operands.B, operands.out]
        if variant == GemmVariant.SCALED_GEMM:
            constraints.extend((operands.A.scale, operands.B.scale))
        elif variant == GemmVariant.GROUPED_GEMM:
            constraints.append(operands.offsets)
        return all(constraint.ptr_alignment_bytes <= 16 for constraint in constraints)

    # Reject unsupported alignment before ranking consumes the profiling budget.
    non_efc_kernels = [
        kernel for kernel in non_efc_kernels if supported_alignment(kernel)
    ]
    efc_kernels = [kernel for kernel in efc_kernels if supported_alignment(kernel)]
    if not config.epilogue_fusion:
        efc_kernels = []
    if bias_node is not None:
        non_efc_kernels = []
    if output_scale_node is not None:
        non_efc_kernels = [
            kernel
            for kernel in non_efc_kernels
            if getattr(kernel, "supports_output_scale", False)
        ]
        efc_kernels = []
    non_efc_kernels, efc_kernels = prefer_pdl_kernels(
        non_efc_kernels, efc_kernels, scaled_use_pdl
    )
    if not non_efc_kernels and not efc_kernels:
        log.debug("No compatible %s kernels found", variant.op_name)
        return

    max_configs = nvgemm_max_configs(
        is_nvfp4,
        max(len(non_efc_kernels), len(efc_kernels)),
    )
    fallback_max_configs = nvgemm_max_configs(
        False,
        max(len(non_efc_kernels), len(efc_kernels)),
    )
    if variant in (GemmVariant.GEMM, GemmVariant.SCALED_GEMM) and mm_inputs is not None:
        heuristics = get_nvgemm_heuristics()
        unfiltered_efc_kernels = efc_kernels
        non_efc_kernels = heuristics.filter_kernels(
            non_efc_kernels,
            mm_inputs,
            max_configs,
            accumulator_type,
            is_nvfp4=is_nvfp4,
            swap_ab=swap_ab,
            fallback_count=fallback_max_configs,
        )
        efc_kernels = heuristics.filter_kernels(
            efc_kernels,
            mm_inputs,
            max_configs,
            accumulator_type,
            is_nvfp4=is_nvfp4,
            swap_ab=swap_ab,
            fallback_count=fallback_max_configs,
        )
        if variant in (GemmVariant.GEMM, GemmVariant.SCALED_GEMM):
            wide_tile_ns = (64, 128) if variant == GemmVariant.GEMM else (128, 256)
            for tile_n in wide_tile_ns:
                wide_kernels = [
                    kernel
                    for kernel in unfiltered_efc_kernels
                    if kernel.metadata.design.tile_shape[1] == tile_n
                ]
                ranked = heuristics.filter_kernels(
                    wide_kernels,
                    mm_inputs,
                    1,
                    accumulator_type,
                    is_nvfp4=is_nvfp4,
                    swap_ab=swap_ab,
                )
                if ranked and ranked[0] not in efc_kernels:
                    efc_kernels.append(ranked[0])
    else:
        # TODO(nikhilap): Enable heuristics for grouped GEMM
        # when nvMatmulHeuristics adds support
        if variant == GemmVariant.GROUPED_GEMM:
            non_efc_kernels = _select_grouped_gemm_kernels(non_efc_kernels, max_configs)
            efc_kernels = _select_grouped_gemm_kernels(efc_kernels, max_configs)
        else:
            non_efc_kernels = non_efc_kernels[:max_configs]
            efc_kernels = efc_kernels[:max_configs]

    all_kernels = [(kernel, False) for kernel in non_efc_kernels] + [
        (kernel, True) for kernel in efc_kernels
    ]

    # When a bias is baked in, it is appended as the last caller input so the
    # scheduler tracks it as a read; the caller/kernel split it back off.
    caller_input_nodes = list(input_nodes)
    if bias_node is not None:
        caller_input_nodes.append(bias_node)
    if output_scale_node is not None:
        caller_input_nodes.append(output_scale_node)

    num_added = 0
    for kernel, supports_epilogue_fusion in all_kernels:
        # The vendored block-scaled kernel has a dedicated runtime alpha
        # argument. Advertise fusion so a pure scalar multiply can select that
        # path without requiring the heavier generic EFC kernel.
        supports_epilogue_fusion = (
            supports_epilogue_fusion or output_scale_node is not None
        )
        name = f"{variant.op_name}_{next(NVUniversalGemmCaller.index_counter)}"
        workspace_size = kernel.get_workspace_size(args).size_bytes
        try:
            caller = NVUniversalGemmCaller(
                name=name,
                input_nodes=caller_input_nodes,
                layout=layout,
                kernel=kernel,
                accumulator_type=accumulator_type,
                workspace_size=workspace_size,
                variant=variant,
                scale_type_a=scale_type_a,
                scale_type_b=scale_type_b,
                swizzle_type_a=swizzle_type_a,
                swizzle_type_b=swizzle_type_b,
                supports_epilogue_fusion=supports_epilogue_fusion,
                swap_ab=swap_ab,
                kernel_layout=kernel_layout,
                bias_node=bias_node,
                output_scale_node=output_scale_node,
            )
            # Consider without guards; output_node() guards the selected kernel.
            # See Note: [NVGEMM dynamic shapes]
            if not caller._check_guarded_requirements(install_guards=False):
                continue
            choices.append(caller)
            num_added += 1
        except Exception:
            # Broad: caller construction touches cutlass.operators / fake-mode tensors
            # which can raise types other than RuntimeError/ValueError. A single
            # bad choice should never abort the rest of autotune choice population.
            log.debug("Failed to create %s choice", variant.op_name, exc_info=True)

    log.debug("Added %d %s choices", num_added, variant.op_name)


def _transposed_kernel_layout(layout: Layout) -> FixedLayout:
    m, n = layout.size[0], layout.size[1]
    return FixedLayout(layout.device, layout.dtype, [n, m], [1, n])


def add_nv_universal_gemm_choices(
    choices: list[ChoiceCaller],
    layout: Layout,
    inputs: MMKernelInputs,
    accumulator_type: torch.dtype | None = None,
) -> None:
    """
    Add NVIDIA Universal GEMM kernels to the autotune choices.

    Thin wrapper around _add_nv_gemm_choices_impl for regular GEMM.
    """
    if not ensure_nv_universal_gemm_available():
        log.debug(
            "cutlass.operators not available, skipping NVIDIA Universal GEMM choices"
        )
        return

    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=inputs.nodes(),
        variant=GemmVariant.GEMM,
        accumulator_type=accumulator_type or torch.float32,
        mm_inputs=inputs,
    )

    # swap_ab: swap A/B so the large N goes on the M-axis, improving tile
    # utilization for small-M / tall-skinny shapes (M << N). The kernel computes
    # (N, M) and the runtime writes it into a transposed view of the (M, N)
    # output. Mirrors the scaled path (see add_nv_universal_scaled_gemm_choices)
    # but without scale operands. Only valid for 2D mm: this entry point also
    # serves BMM (layout [B, M, N]), where the (M, N) / 2D-PermuteView swap logic
    # would be wrong, so skip it there.
    if not config.nvgemm_swap_ab or len(layout.size) != 2:
        return
    swap_kernel_layout = _transposed_kernel_layout(layout)
    # Rank swap configs with the heuristic on the SWAPPED (N, M, K) problem:
    # new mat1 = mat_b.t() (N, K) row, new mat2 = mat_a.t() (K, M) col. Without
    # this, the swap variant would fall back to an unranked prefix and miss the
    # small-tile configs that make swap_ab win.
    mat_a, mat_b = inputs.mat1mat2()
    swap_inputs = MMKernelInputs(
        [PermuteView.create(mat_b, [1, 0]), PermuteView.create(mat_a, [1, 0])],
        out_dtype=layout.dtype,
    )
    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=inputs.nodes(),
        variant=GemmVariant.GEMM,
        accumulator_type=accumulator_type or torch.float32,
        mm_inputs=swap_inputs,
        swap_ab=True,
        kernel_layout=swap_kernel_layout,
    )


def add_nv_universal_addmm_choices(
    choices: list[ChoiceCaller],
    layout: Layout,
    inputs: MMKernelInputs,
    bias_node: Buffer,
    alpha: float | int = 1,
    beta: float | int = 1,
    accumulator_type: torch.dtype | None = None,
) -> None:
    """Add NVGEMM addmm choices: ``bias + mat1 @ mat2`` via an EFC bias-add
    epilogue.

    Only the plain ``alpha == beta == 1`` case is handled; other scalings fall
    back to the remaining backends. ``bias_node`` should be the original
    (un-expanded) bias so a 1D row vector routes to the row-broadcast epilogue
    impl -- passing the (M, N) broadcast *view* is rejected by cutlass.operators.
    """
    if not ensure_nv_universal_gemm_available():
        return
    # Bias-add requires an epilogue-fusion-capable (EFC) kernel.
    if not config.epilogue_fusion:
        return
    if alpha != 1 or beta != 1:
        return

    # Only broadcastable row-vector or full biases are supported. The bias last
    # dim must match N; higher-rank or column-only biases are left to fallbacks.
    n = layout.size[-1]
    bias_size = bias_node.get_size()
    # Only rank-1 (row vector) or rank-2 (full) biases are supported. The
    # epilogue indexes bias_size[-1], so a rank-0 scalar bias would IndexError;
    # reject it (and higher-rank biases) so they fall through to other backends.
    if not 1 <= len(bias_size) <= 2:
        return
    if not V.graph.sizevars.statically_known_equals(bias_size[-1], n):
        return

    mat1, mat2 = inputs.mat1mat2()
    gemm_inputs = MMKernelInputs([mat1, mat2])
    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=[mat1, mat2],
        variant=GemmVariant.GEMM,
        accumulator_type=accumulator_type or torch.float32,
        mm_inputs=gemm_inputs,
        bias_node=bias_node,
    )


def add_nv_universal_grouped_gemm_choices(
    choices: list[ChoiceCaller],
    layout: Layout,
    input_nodes: list[Buffer],
    accumulator_type: torch.dtype | None = None,
) -> None:
    """
    Add NVIDIA Universal Grouped GEMM kernels to the autotune choices.

    Thin wrapper around _add_nv_gemm_choices_impl for grouped GEMM.

    For grouped GEMM (contiguous offset variant):
    - A is (TotalM, K) with problems stacked along M
    - B is (G, K, N) where B[i] is the weight for problem i
    - offsets is (G,) marking where each problem ends in A
    - Output is (TotalM, N)
    """
    if not ensure_nv_universal_gemm_available():
        log.debug(
            "cutlass.operators not available, skipping NVIDIA Universal Grouped GEMM choices"
        )
        return

    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=input_nodes,
        variant=GemmVariant.GROUPED_GEMM,
        accumulator_type=accumulator_type or torch.float32,
    )


def add_nv_universal_scaled_gemm_choices(
    choices: list[ChoiceCaller],
    layout: Layout,
    input_nodes: list[Buffer],
    accumulator_type: torch.dtype | None = None,
    kernel_inputs: MMKernelInputs | None = None,
    output_scale_node: Buffer | None = None,
) -> None:
    """
    Add NVIDIA Universal Scaled GEMM (FP8) kernels to the autotune choices.

    The scaling type is inferred from the input shapes/dtypes.
    If the scaling mode is unsupported by NVGEMM, this function returns without
    adding any choices.
    """
    if not ensure_nv_universal_gemm_available():
        return

    from torch._inductor.utils import infer_scale_swizzle, infer_scale_swizzle_ir

    if len(input_nodes) < 4:
        return

    mat_a, mat_b, scale_a, scale_b = input_nodes[:4]

    scale_type_a, swizzle_type_a = infer_scale_swizzle_ir(mat_a, scale_a)
    scale_type_b, swizzle_type_b = infer_scale_swizzle_ir(
        mat_b, scale_b, transpose=True
    )

    if scale_type_a is None or scale_type_b is None:
        mat_a_hint = _create_dummy_tensor_from_layout(
            mat_a.get_layout(), dtype_override=mat_a.get_dtype()
        )
        mat_b_hint = _create_dummy_tensor_from_layout(
            mat_b.get_layout(), dtype_override=mat_b.get_dtype()
        )
        scale_a_hint = _create_dummy_tensor_from_layout(scale_a.get_layout())
        scale_b_hint = _create_dummy_tensor_from_layout(scale_b.get_layout())
        if (
            mat_a_hint is not None
            and mat_b_hint is not None
            and scale_a_hint is not None
            and scale_b_hint is not None
        ):
            if scale_type_a is None:
                scale_type_a, swizzle_type_a = infer_scale_swizzle(
                    mat_a_hint, scale_a_hint
                )
            if scale_type_b is None:
                scale_type_b, swizzle_type_b = infer_scale_swizzle(
                    mat_b_hint.t(), scale_b_hint
                )

    if scale_type_a is None or scale_type_b is None:
        return

    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=input_nodes,
        variant=GemmVariant.SCALED_GEMM,
        accumulator_type=accumulator_type or torch.float32,
        mm_inputs=kernel_inputs,
        scale_type_a=scale_type_a,
        scale_type_b=scale_type_b,
        swizzle_type_a=swizzle_type_a,
        swizzle_type_b=swizzle_type_b,
        output_scale_node=output_scale_node,
    )

    # Automatically expose the transposed orientation for decode-shaped NVFP4
    # problems. The existing config remains an opt-in for other scaled GEMMs.
    if kernel_inputs is None:
        if not config.nvgemm_swap_ab:
            return
    else:
        m, n, _ = kernel_inputs.mnk_hinted()
        if not use_swap_ab_for_scaled_gemm(
            kernel_inputs.dtype(kernel_inputs._mat1_idx),
            kernel_inputs.dtype(kernel_inputs._mat2_idx),
            scale_type_a,
            scale_type_b,
            m,
            n,
        ):
            return

    # In the IR, mat_a=(M, K/2) row-major, mat_b=(K/2, N) column-major (already .t()).
    # swap_ab computes: un_transpose(mat_b) @ transpose(mat_a) = (N,K/2)@(K/2,M) = (N,M).
    # Scales: new A uses scale_b (weight scale), new B uses scale_a (activation scale).
    # The un-transposed mat_b is (N, K/2) row-major — same as the original weight.
    # The transposed mat_a is (K/2, M) column-major.
    # Both have the same layout pattern as the original (row-major A, column-major B).

    # Scale inference: new A is the original weight (N, K/2), no transpose.
    # For infer_scale_swizzle_ir, we need to pass the un-transposed shape.
    # mat_b.t() gives (N, K/2) — but we use transpose=True on mat_b itself
    # since mat_b is (K/2, N), so transpose=True flips it to (N, K/2).
    swap_scale_type_a, swap_swizzle_type_a = infer_scale_swizzle_ir(
        mat_b, scale_b, transpose=True
    )
    # New B is the original activation (M, K/2), used transposed as (K/2, M).
    # infer_scale_swizzle_ir with transpose=True on mat_a flips (M, K/2) to (K/2, M).
    swap_scale_type_b, swap_swizzle_type_b = infer_scale_swizzle_ir(
        mat_a, scale_a, transpose=True
    )

    if swap_scale_type_a is None or swap_scale_type_b is None:
        return

    # Kernel output shape is (N, M) — the transpose of the original (M, N)
    swap_kernel_layout = _transposed_kernel_layout(layout)

    # Rank against the transposed (N, M, K) problem.  Using the original
    # MMKernelInputs here hides the narrow-N tactics that make this transform
    # useful for decode-sized M.
    swap_inputs = MMKernelInputs(
        [PermuteView.create(mat_b, [1, 0]), PermuteView.create(mat_a, [1, 0])],
        out_dtype=layout.dtype,
    )
    _add_nv_gemm_choices_impl(
        choices=choices,
        layout=layout,
        input_nodes=input_nodes,
        variant=GemmVariant.SCALED_GEMM,
        accumulator_type=accumulator_type or torch.float32,
        mm_inputs=swap_inputs,
        scale_type_a=swap_scale_type_a,
        scale_type_b=swap_scale_type_b,
        swizzle_type_a=swap_swizzle_type_a,
        swizzle_type_b=swap_swizzle_type_b,
        swap_ab=True,
        kernel_layout=swap_kernel_layout,
        output_scale_node=output_scale_node,
    )
