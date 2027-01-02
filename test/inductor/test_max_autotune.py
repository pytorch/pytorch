# Owner(s): ["module: inductor"]
import contextlib
import dataclasses
import functools
import inspect
import json
import logging
import math
import os
import random
import re
import tempfile
import time
import unittest
from collections.abc import Callable
from unittest import mock
from unittest.mock import patch

import sympy

import torch
import torch._inductor.async_compile
from torch import multiprocessing as mp, nn
from torch._dynamo import reset
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.testing import (
    CompileCounterWithBackend,
    rand_strided,
    reset_rng_state,
)
from torch._dynamo.utils import counters, identity, same
from torch._inductor import config, ir
from torch._inductor.autotune_process import (
    _TestBenchmarkRequest,
    _TestCodeCacheBenchmarkRequest,
    _TestEnvBenchmarkRequest,
    _visible_devices_env_vars,
    AsyncAutotuner,
    AutotuneProcessPool,
    ExternKernelBenchmarkRequest,
    get_visible_devices_env_var,
    run_autotune_in_subprocess,
    TritonBenchmarkRequest,
    TuningProcess,
    TuningProcessPool,
    TuningThreadPool,
    use_pipelined_autotuning,
)
from torch._inductor.codegen.common import WorkspaceArg
from torch._inductor.graph import GraphLowering
from torch._inductor.heuristics.registry import (
    get_registered_heuristic_class,
    override_template_heuristics,
)
from torch._inductor.heuristics.template.decompose_k import (
    decompose_k_split_bounds,
    filter_decompose_k_splits,
)
from torch._inductor.heuristics.template.triton import (
    BlackwellGPUGemmConfig,
    CUDAMMTemplateConfigHeuristic,
    CUDAPersistentTMATemplateConfigHeuristic,
    GemmConfig,
    get_shared_memory_checker_opts,
    ROCmMMTemplateConfigHeuristic,
    XPUMMTemplateConfigHeuristic,
    XPUPersistentMMTemplateConfigHeuristic,
    XPUPersistentTMATemplateConfigHeuristic,
)
from torch._inductor.ir import Buffer, ChoiceCaller, FixedLayout, FlexibleLayout
from torch._inductor.kernel.mm import (
    blackwell_ws_persistent_tma_mm_template,
    mm_template,
    persistent_mm_template,
    persistent_tma_mm_template,
)
from torch._inductor.kernel.mm_plus_mm import aten_mm_plus_mm
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.triton_heuristics import CachingAutotuner, pointwise
from torch._inductor.scheduler import Scheduler
from torch._inductor.select_algorithm import (
    add_feedback_saver,
    add_preprocessing_fn,
    AlgorithmSelectorCache,
    autotune_select_algorithm,
    clear_feedback_savers,
    clear_preprocessing_fns,
    ExternKernelCaller,
    GeneratedCodeCache,
    NoValidChoicesError,
    TritonTemplate,
    TritonTemplateCaller,
)
from torch._prims_common import compute_required_storage_length
from torch.testing._internal.common_cuda import (
    PLATFORM_SUPPORTS_FP8,
    SM90OrLater,
    tf32_off,
)
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    _static_skip_if,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    random_matrix_with_scaled_reduction_dim,
    recover_orig_fp32_precision,
    requires_xpu,
    skipIfRocm,
    skipIfTorchInductor,
    TEST_WITH_ROCM,
    TEST_XPU,
)
from torch.testing._internal.logging_utils import multiple_logs_to_string
from torch.utils._triton import (
    has_datacenter_blackwell_tma_device,
    has_triton_cuda_tma_device,
    has_triton_stable_tma_api,
)


aten = torch.ops.aten
from torch._inductor.codegen.cuda.cuda_env import is_datacenter_blackwell_arch
from torch._inductor.mock_cache import global_stats, PatchCaches, Stats
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache, get_k_splits, run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing import FileCheck
from torch.testing._internal.common_utils import skipIfXpu
from torch.testing._internal.inductor_utils import (
    get_func_call,
    get_kernel_launch,
    GPU_TYPE,
    HAS_CPU,
    HAS_CUDA_AND_TRITON,
    HAS_GPU,
    running_on_tdm_device,
)


if HAS_CUDA_AND_TRITON:
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")


_PRIOR_FP32_MATMUL_PRECISION: str | None = None


def setUpModule():
    global _PRIOR_FP32_MATMUL_PRECISION
    _PRIOR_FP32_MATMUL_PRECISION = torch.get_float32_matmul_precision()
    if torch.version.hip:
        # Temporary: TF32 accuracy issues on ROCm fail these tests; use FP32
        # as reference to ensure the generated triton kernels are adequately
        # tested. Track in: https://github.com/pytorch/pytorch/issues/169392
        torch.set_float32_matmul_precision("highest")
    else:
        torch.set_float32_matmul_precision("high")


def tearDownModule():
    global _PRIOR_FP32_MATMUL_PRECISION
    if _PRIOR_FP32_MATMUL_PRECISION is not None:
        torch.set_float32_matmul_precision(_PRIOR_FP32_MATMUL_PRECISION)
        _PRIOR_FP32_MATMUL_PRECISION = None


def benchmark_choice(choice, args, out, expected_out, timings):
    result = choice.benchmark(*args, out=out)
    if expected_out is not None:
        torch.testing.assert_close(out, expected_out)

    timings.copy_(torch.tensor(result))


class FailChoiceCaller(ChoiceCaller):
    def benchmark(self, *args, out):
        raise RuntimeError("This choice caller will always throw")


@unittest.mock.patch(
    "torch._inductor.select_algorithm.TritonTemplate.test_cache", new=True
)
@config.patch(enable_caching_generated_triton_templates=True)
@instantiate_parametrized_tests
class TestMaxAutotune(TestCase):
    def _make_matrices(self, M, K, N, *batch_dims, dtype, device, requires_grad):
        make_matrix = functools.partial(
            random_matrix_with_scaled_reduction_dim,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )
        a = make_matrix(M, K, *batch_dims, reduction_dim=-1)
        b = make_matrix(K, N, *batch_dims, reduction_dim=-2)
        return a, b

    @parametrize("dynamic", (False, True))
    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_max_autotune_mm_plus_mm_zero_size_input(self, dynamic, search_space):
        """
        Make sure autotuning mm_plus_mm with zero-size input works without crashes.
        """
        m, n, k = 0, 1536, 64

        def mm_plus_mm(a, b, c, d):
            return a @ b + c @ d

        a = torch.randn(m, k).to(GPU_TYPE)
        b = torch.randn(k, n).to(GPU_TYPE)
        c = torch.randn(m, k).to(GPU_TYPE)
        d = torch.randn(k, n).to(GPU_TYPE)

        with config.patch(
            {"max_autotune": True, "max_autotune_gemm_search_space": search_space}
        ):
            torch.compile(mm_plus_mm, dynamic=dynamic)(a, b, c, d)

    def test_max_autotune_includes_max_autotune_pointwise_configs(self):
        """
        Verify that `max_autotune` includes all pointwise configs from
        `max_autotune_pointwise` for 1D, 2D, and 3D pointwise kernels.
        """
        # Fake device properties for this unit test; no CUDA state is needed.
        triton_meta = {
            "device": DeviceProperties(
                type="cuda",
                index=0,
                multi_processor_count=1,
                cc=80,
                major=8,
                max_threads_per_block=1024,
                warp_size=32,
            )
        }
        inductor_meta_common = {"autotune_pointwise": False}

        for size_hints in (
            {"x": 2048},
            {"x": 128, "y": 256},
            {"x": 64, "y": 64, "z0_": 64},
        ):
            with self.subTest(size_hints=size_hints):
                max_autotune_configs = pointwise(
                    size_hints,
                    triton_meta=triton_meta,
                    inductor_meta={**inductor_meta_common, "max_autotune": True},
                    return_configs=True,
                )
                max_autotune_pointwise_configs = pointwise(
                    size_hints,
                    triton_meta=triton_meta,
                    inductor_meta={
                        **inductor_meta_common,
                        "max_autotune_pointwise": True,
                    },
                    return_configs=True,
                )

                self.assertEqual(
                    len(max_autotune_configs),
                    len(max_autotune_pointwise_configs),
                    "max_autotune should include all pointwise configs from max_autotune_pointwise",
                )

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "Hopper-style mm_persistent_tma template is shadowed by the Blackwell warp-specialized TMA template on data-center Blackwell. Covered by test_max_autotune_blackwell.py",
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    @parametrize("tma_store", (False, True))
    def test_max_autotune_regular_mm_persistent_tma(
        self,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
        tma_store: bool,
    ):
        def mm(a, b):
            # TMA requires 16-byte alignment: here we repeat the dims
            # by the factor of 8, as float16 is 2-byte. All dims are
            # repeated due to the possible transpositions below.
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)

            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T

            return torch.mm(a, b)

        M, N, K = 21, 31, 11
        a = (
            torch.randn(*((K, M) if a_transposed else (M, K)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        b = (
            torch.randn(*((N, K) if b_transposed else (K, N)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "triton.enable_template_tma_store": tma_store,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
            }
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=dynamic), a, b)
            c_expected = mm(a, b)

        if has_triton_stable_tma_api():
            make_desc_api = "triton.language.make_tensor_descriptor"
            read_api = "tl.load_tensor_descriptor"
            if tma_store:
                # Note: The tma_descriptor0 is generated by the kernel. If the
                # code generation process changes this could change.
                write_api = "tma_descriptor0.store"
            else:
                write_api = "tl.store"
        else:
            make_desc_api = (
                "triton.language.extra.cuda.experimental_device_tensormap_create2d"
            )
            read_api = "tl._experimental_descriptor_load"
            # TMA store is not supported with the experimental API
            write_api = "tl.store"

        # Verify that we are using a TMA implementation
        FileCheck().check("triton_tem_fused_mm").check(make_desc_api).check(
            read_api
        ).check(write_api).run(code[0])

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("template", ("mm_xpu_persistent", "mm_xpu_non_persistent"))
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_max_autotune_xpu_mm_templates(
        self,
        template: str,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
        dtype: torch.dtype,
    ):
        from torch.xpu._utils import XPUArch

        def mm(a, b):
            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T
            return torch.mm(a, b)

        # Multiples of 8 keep every orientation 16-byte aligned; no tile multiples.
        M, N, K = 168, 248, 88
        a = torch.randn(
            *((K, M) if a_transposed else (M, K)), dtype=dtype, device=GPU_TYPE
        )
        b = torch.randn(
            *((N, K) if b_transposed else (K, N)), dtype=dtype, device=GPU_TYPE
        )

        # The templates are gated to Xe2 or later; force it so CI on PVC runs them.
        with (
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": template,
                }
            ),
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=dynamic), a, b)

        checker = (
            FileCheck()
            .check("triton_tem_fused_mm")
            .check("triton.language.make_tensor_descriptor")
            .check("tl.load_tensor_descriptor")
        )
        checker.run(code[0])
        torch.testing.assert_close(c_actual, mm(a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_persistent_mm_executes_barrier(self):
        from torch.xpu._utils import XPUArch

        M, N, K = 168, 248, 88
        a = torch.randn((M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=torch.bfloat16, device=GPU_TYPE)

        # A threshold of 1 makes the runtime barrier condition true for these
        # non-empty matrices, exercising the barrier path in the executed kernel.
        with (
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            mock.patch.object(
                XPUPersistentMMTemplateConfigHeuristic,
                "TILE_BARRIER_MIN_K_STEPS",
                1,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "mm_xpu_persistent",
                }
            ),
        ):
            c_actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        # The default threshold also emits the barrier, so check the patched value.
        FileCheck().check_regex(r"TILE_BARRIER_MIN_K_STEPS : tl.constexpr = 1\b").check(
            "tl.debug_barrier"
        ).run(code[0])
        torch.testing.assert_close(c_actual, torch.mm(a, b), atol=1e-2, rtol=1e-2)

    def _compile_mm_with_xpu_templates_toggled(self, a, b, record_choice):
        """Compile mm on Xe2 with the XPU templates on and off; returns the outputs."""
        from torch.xpu._utils import XPUArch

        results = {}
        for enable_xpu_templates in (True, False):

            def record_choices(choices, enabled=enable_xpu_templates):
                for choice in choices:
                    record_choice(enabled, choice)
                return choices

            add_preprocessing_fn(record_choices)
            try:
                torch._dynamo.reset()
                with (
                    fresh_cache(),
                    mock.patch(
                        "torch.xpu._utils.get_xpu_arch",
                        return_value=XPUArch.Xe2,
                    ),
                    config.patch(
                        {
                            "max_autotune": True,
                            "triton.native_matmul": False,
                            "triton.enable_xpu_mm_templates": enable_xpu_templates,
                        }
                    ),
                ):
                    results[enable_xpu_templates] = torch.compile(
                        lambda x, y: torch.mm(x, y)
                    )(a, b)
            finally:
                clear_preprocessing_fns(clear_defaults=False)
        return results

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_mm_templates_reject_misaligned_k(self):
        M, N, K = 168, 248, 90
        a = torch.randn((M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        triton_mm_choices: dict[bool, list[str]] = {True: [], False: []}
        triton_mm_choice_names: dict[bool, list[str]] = {True: [], False: []}

        def record_choice(enabled, choice):
            if choice.name.startswith("triton_mm"):
                triton_mm_choice_names[enabled].append(choice.name)
                triton_mm_choices[enabled].append(choice.description)

        results = self._compile_mm_with_xpu_templates_toggled(a, b, record_choice)

        self.assertTrue(triton_mm_choices[True])
        self.assertFalse(
            any("mm_xpu_" in name for name in triton_mm_choice_names[True]),
            triton_mm_choice_names[True],
        )
        self.assertEqual(
            sorted(triton_mm_choices[True]),
            sorted(triton_mm_choices[False]),
        )
        torch.testing.assert_close(results[True], a @ b, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_mm_templates_aoti_dynamic_k(self):
        from torch._inductor import aoti_compile_and_package, aoti_load_package
        from torch.xpu._utils import XPUArch

        class Mm(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        a = torch.randn(168, 88, dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn(88, 248, dtype=torch.bfloat16, device=GPU_TYPE)
        k = torch.export.Dim("k", min=16, max=4096)
        ep = torch.export.export(
            Mm(), (a, b), dynamic_shapes={"a": {1: k}, "b": {0: k}}
        )
        names: list[str] = []

        def record_choices(choices):
            names.extend(choice.name for choice in choices)
            return choices

        add_preprocessing_fn(record_choices)
        try:
            with (
                mock.patch(
                    "torch.xpu._utils.get_xpu_arch",
                    return_value=XPUArch.Xe2,
                ),
                config.patch({"max_autotune": True, "triton.native_matmul": False}),
            ):
                fn = aoti_load_package(aoti_compile_and_package(ep))
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        # AOTI can't check at runtime that K is aligned, so no descriptor template.
        self.assertTrue(names)
        self.assertFalse(any("mm_xpu_" in name for name in names), names)
        a = torch.randn(168, 90, dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn(90, 248, dtype=torch.bfloat16, device=GPU_TYPE)
        torch.testing.assert_close(fn(a, b), a @ b, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_max_autotune_xpu_mm_templates_prune_triton_mm(self, dtype: torch.dtype):
        # Every companion tile fits these sizes, so shape scaling leaves them as is.
        M, N, K = 168, 248, 88
        a = torch.randn((M, K), dtype=dtype, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=dtype, device=GPU_TYPE)
        triton_mm_configs: dict[bool, set[tuple[str, int, int]]] = {
            True: set(),
            False: set(),
        }
        xpu_template_names: dict[bool, set[str]] = {True: set(), False: set()}

        def record_choice(enabled, choice):
            if not choice.name.startswith("triton_mm"):
                return
            if "mm_xpu_" in choice.name:
                xpu_template_names[enabled].add(choice.name.rsplit("_", 1)[0])
                return
            info = choice.info_dict()
            triton_mm_configs[enabled].add(
                (info["tile_shape"], info["num_stages"], info["num_warps"])
            )

        self._compile_mm_with_xpu_templates_toggled(a, b, record_choice)

        # tile_shape is logged as str((BLOCK_M, BLOCK_K, BLOCK_N)).
        companion_configs = {
            (str((c.block_m, c.block_k, c.block_n)), c.num_stages, c.num_warps)
            for c in XPUMMTemplateConfigHeuristic.xpu_template_companion_configs
        }
        self.assertEqual(
            xpu_template_names[True],
            {"triton_mm_xpu_persistent", "triton_mm_xpu_non_persistent"},
        )
        self.assertFalse(xpu_template_names[False])
        # With the XPU templates, triton_mm keeps exactly the companion configs.
        self.assertEqual(triton_mm_configs[True], companion_configs)
        # Without them, the default pool is untouched and strictly larger.
        self.assertTrue(companion_configs < triton_mm_configs[False])

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("template", ("mm_xpu_persistent", "mm_xpu_non_persistent"))
    @parametrize("bias_1d", (False, True))
    def test_max_autotune_xpu_addmm_templates(self, template: str, bias_1d: bool):
        from torch.xpu._utils import XPUArch

        # Every other XPU case in this file drives `mm`. addmm resolves its config
        # heuristic through AddMMConfigMixin, so it needs its own coverage: until it
        # was offered the XPU templates it autotuned against the generic triton_mm
        # pool only, which has no 2D block IO.
        M, N, K = 168, 248, 128
        a = torch.randn((M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        bias = torch.randn(
            (N,) if bias_1d else (M, N), dtype=torch.bfloat16, device=GPU_TYPE
        )

        def addmm(x, y, z):
            return torch.addmm(z, x, y)

        torch._dynamo.reset()
        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": template,
                    # Split-K configs store through pointers; see the split-K test.
                    "test_configs.autotune_choice_desc_regex": r"SPLIT_K=1\b",
                }
            ),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), a, b, bias)

        checker = (
            FileCheck()
            .check("triton_tem_fused_addmm")
            .check("triton.language.make_tensor_descriptor")
            .check("tl.load_tensor_descriptor")
        )
        if template == "mm_xpu_persistent":
            checker.check("tma_descriptor0.store").run(code[0])
        else:
            checker.check("tl.store").run(code[0])
            FileCheck().check_not("tma_descriptor0.store").run(code[0])
        torch.testing.assert_close(
            c_actual, torch.addmm(bias, a, b), atol=1e-2, rtol=1e-2
        )

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize(
        "template,split_k",
        (
            ("mm_xpu_persistent", 1),
            ("mm_xpu_non_persistent", 1),
            ("mm_xpu_non_persistent", 2),
        ),
    )
    def test_max_autotune_xpu_addmm_odd_k_tail(self, template: str, split_k: int):
        from torch.xpu._utils import XPUArch

        # XPU 2D block IO needs an even inner extent, so a descriptor declared over
        # an odd K cannot keep block loads. The template keeps the descriptor over
        # K_MAIN = K // 2 * 2 and folds the last column in with one masked pointer
        # load; drop that and the last column of the product goes missing.
        #
        # An odd K only reaches the template once the row pitch is wider than K.
        # Admission checks each operand's outer extent, and for a contiguous
        # row-major A that extent is K itself - so an odd K there is either declined
        # or padded even by pad_mm, and the tail never runs. A is a slice of a wider
        # buffer, which is what cat plus comprehensive padding produce in a graph.
        M, N, K, K_STRIDE = 168, 248, 89, 96
        a = torch.randn((M, K_STRIDE), dtype=torch.bfloat16, device=GPU_TYPE)[:, :K]
        self.assertEqual(a.stride(), (K_STRIDE, 1))
        b = torch.randn((K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        # Make the odd column dominate the result so losing it cannot land inside
        # the tolerance by accident.
        b[K - 1].fill_(8.0)
        bias = torch.randn((M, N), dtype=torch.bfloat16, device=GPU_TYPE)

        def addmm(x, y, z):
            return torch.addmm(z, x, y)

        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": template,
                    "test_configs.autotune_choice_desc_regex": rf"SPLIT_K={split_k}\b",
                }
            ),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), a, b, bias)

        # The template, not a fallback, took the odd K over the wider row pitch.
        FileCheck().check("triton_tem_fused_addmm").check(f"K = {K}").check(
            f"stride_am = {K_STRIDE}"
        ).run(code[0])
        torch.testing.assert_close(
            c_actual, torch.addmm(bias, a, b), atol=1e-2, rtol=1e-2
        )

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_addmm_split_k_shared_workspace(self):
        from torch._inductor.heuristics.template.triton import (
            XPUNonPersistentMMTemplateConfigHeuristic,
        )
        from torch.xpu._utils import XPUArch

        # Two split-K kernels share only the fixed 1 KiB counter workspace
        # (ZERO_PER_GRAPH); each kernel keeps its own uninitialized fp32
        # partials workspace so runtime never zero-fills the partials.
        K = 512
        a1 = torch.randn((256, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b1 = torch.randn((K, 256), dtype=torch.bfloat16, device=GPU_TYPE)
        bias1 = torch.randn((256, 256), dtype=torch.bfloat16, device=GPU_TYPE)
        a2 = torch.randn((768, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b2 = torch.randn((K, 768), dtype=torch.bfloat16, device=GPU_TYPE)

        def fn(a1, b1, bias1, a2, b2):
            c1 = torch.addmm(bias1, a1, b1)
            # Depending on c1 orders the second kernel after the first.
            return torch.addmm(c1.repeat(3, 3), a2, b2)

        args = (a1, b1, bias1, a2, b2)
        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            # Enable descriptor_store on the heuristic so check_not below
            # actually exercises the SPLIT_K == 1 descriptor-store gate.
            mock.patch.object(
                XPUNonPersistentMMTemplateConfigHeuristic,
                "descriptor_store",
                True,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "mm_xpu_non_persistent",
                    "test_configs.autotune_choice_desc_regex": r"SPLIT_K=4\b",
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(fn), *args)

        ws = f"workspace_splitk_xpu_{a1.device.index}"
        # One 1 KiB counter allocation and one zero-fill serve both kernels;
        # the two per-call fp32 partials buffers are uninitialized and freed.
        FileCheck().check_count(
            f"{ws} = empty_strided_xpu((256, ), (1, ), torch.int32)", 1, exactly=True
        ).run(code[0])
        FileCheck().check_count(f"{ws}.zero_()", 1, exactly=True).run(code[0])
        FileCheck().check_count(".zero_()", 1, exactly=True).run(code[0])
        self.assertEqual(
            len(
                re.findall(
                    r"workspace_\d+ = empty_strided_xpu\([^\n]+torch\.float32\)",
                    code[0],
                )
            ),
            2,
        )
        self.assertEqual(
            len(re.findall(r"\bdel\b[^\n]*\bworkspace_\d+\b", code[0])),
            2,
        )
        FileCheck().check_count("SPLIT_K : tl.constexpr = 4", 2, exactly=True).run(
            code[0]
        )
        # The reduced tile is stored through pointers, not a descriptor.
        FileCheck().check_not("tma_descriptor0.store").run(code[0])
        expected = fn(*(t.float() for t in args))
        torch.testing.assert_close(actual.float(), expected, atol=0.5, rtol=2e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("cpp_wrapper", (False, True))
    def test_max_autotune_xpu_addmm_unbacked_descriptor_store(self, cpp_wrapper: bool):
        from torch.xpu._utils import XPUArch

        # When M contains an unbacked symbol (381 + u0 from nonzero + cat) and
        # an epilogue shares the static bias, Scheduler template-fusion
        # benchmarking renders the descriptor store before scheduler.codegen().
        # Precomputing (381 + u0) as ps0 would emit ps0 at wrapper entry before
        # u0 is bound (UnboundLocalError in Python, undeclared u0 in cpp_wrapper).
        def fn(mask, a, pool, w, bias):
            idx = torch.nonzero(mask).squeeze(-1)
            x = torch.cat([a, pool[idx]], dim=0)
            return torch.addmm(bias, x, w) + bias

        mask = torch.rand(1024, device=GPU_TYPE) > 0.5
        a = torch.randn((381, 512), dtype=torch.bfloat16, device=GPU_TYPE)
        pool = torch.randn((1024, 512), dtype=torch.bfloat16, device=GPU_TYPE)
        w = torch.randn((512, 512), dtype=torch.bfloat16, device=GPU_TYPE)
        bias = torch.randn((512,), dtype=torch.bfloat16, device=GPU_TYPE)

        torch._dynamo.reset()
        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "cpp_wrapper": cpp_wrapper,
                    "max_autotune_gemm": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "mm_xpu_persistent",
                    "test_configs.max_mm_configs": 2,
                }
            ),
        ):
            actual, code = run_and_get_code(
                torch.compile(fn, fullgraph=True), mask, a, pool, w, bias
            )

        FileCheck().check("triton_tem_fused_").check("make_tensor_descriptor").check(
            ".store(["
        ).run(code[0])
        if cpp_wrapper:
            FileCheck().check_not("int64_t ps0").run(code[0])
        else:
            FileCheck().check_not("ps0 =").run(code[0])
        torch.testing.assert_close(
            actual, fn(mask, a, pool, w, bias), atol=2e-2, rtol=2e-2
        )

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("template", ("bmm_xpu_persistent", "bmm_xpu_non_persistent"))
    def test_max_autotune_xpu_bmm_templates(self, template: str):
        from torch.xpu._utils import XPUArch

        B, M, N, K = 8, 128, 256, 128
        a = torch.randn((B, M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((B, K, N), dtype=torch.bfloat16, device=GPU_TYPE)

        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": template,
                }
            ),
        ):
            c_actual, code = run_and_get_code(
                torch.compile(lambda x, y: torch.bmm(x, y)), a, b
            )

        # Per-batch descriptor loads, the tile loop, and the rank-3 descriptor
        # store (with pre-cast for 2D block stores); a pointer store would still
        # be numerically correct.
        FileCheck().check("triton_tem_fused_bmm").check(
            "tl.make_tensor_descriptor"
        ).check("for tile_id in tl.range(").check("tl.load_tensor_descriptor").check(
            "acc = acc.to("
        ).check("tma_descriptor0.store([").run(code[0])
        FileCheck().check_not("tl.store(out_ptr").run(code[0])
        torch.testing.assert_close(c_actual, torch.bmm(a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("template", ("bmm_xpu_persistent", "bmm_xpu_non_persistent"))
    @parametrize("inp_shape", ("full", "row", "matrix", "cancel"))
    def test_max_autotune_xpu_baddbmm_templates(self, template: str, inp_shape: str):
        from torch.xpu._utils import XPUArch

        B, M, N, K = 8, 128, 256, 128
        a = torch.randn((B, M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((B, K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        if inp_shape == "cancel":
            # Catches pre-casting acc to bf16 before addmm_epilogue: cancelling
            # a@b against bf16(a@b) exposes ~0.125 double-rounding error.
            inp = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
            beta, alpha = 1.0, -1.0
        else:
            # inp broadcasts to [B, M, N] from each of these.
            inp = torch.randn(
                {"full": (B, M, N), "row": (N,), "matrix": (M, N)}[inp_shape],
                dtype=torch.bfloat16,
                device=GPU_TYPE,
            )
            beta, alpha = 0.5, 2.0

        def baddbmm(z, x, y):
            return torch.baddbmm(z, x, y, beta=beta, alpha=alpha)

        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": template,
                }
            ),
        ):
            c_actual, code = run_and_get_code(torch.compile(baddbmm), inp, a, b)

        if template == "bmm_xpu_persistent":
            FileCheck().check("triton_tem_fused_baddbmm").check(
                "tl.load_tensor_descriptor"
            ).check("tma_descriptor0.store([").run(code[0])
            FileCheck().check_not("tl.store(out_ptr").run(code[0])
            FileCheck().check_not("acc = acc.to(").run(code[0])
        else:
            # Non-persistent baddbmm uses pointer stores (no TMA_STORE pre-cast);
            # the `cancel` case below checks numeric precision end-to-end.
            FileCheck().check("triton_tem_fused_baddbmm").check(
                "tl.load_tensor_descriptor"
            ).check("tl.store(out_ptr").run(code[0])
            FileCheck().check_not("tma_descriptor0.store([").run(code[0])
        torch.testing.assert_close(c_actual, baddbmm(inp, a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("layout", ("tn", "nt"))
    def test_max_autotune_xpu_bmm_templates_transposed(self, layout: str):
        from torch.xpu._utils import XPUArch

        B, M, N, K = 4, 128, 256, 128
        if layout == "tn":
            a = torch.randn((B, K, M), dtype=torch.bfloat16, device=GPU_TYPE).mT
            b = torch.randn((B, K, N), dtype=torch.bfloat16, device=GPU_TYPE)
            expected_flag = "A_ROW_MAJOR : tl.constexpr = False"
        else:
            a = torch.randn((B, M, K), dtype=torch.bfloat16, device=GPU_TYPE)
            b = torch.randn((B, N, K), dtype=torch.bfloat16, device=GPU_TYPE).mT
            expected_flag = "B_ROW_MAJOR : tl.constexpr = False"

        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "bmm_xpu_persistent",
                }
            ),
        ):
            c_actual, code = run_and_get_code(
                torch.compile(lambda x, y: torch.bmm(x, y)), a, b
            )

        FileCheck().check("triton_tem_fused_bmm").check(expected_flag).check(
            "tl.load_tensor_descriptor"
        ).check("tma_descriptor0.store([").run(code[0])
        torch.testing.assert_close(c_actual, torch.bmm(a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_bmm_templates_pointer_store_fallback(self):
        from torch.xpu._utils import XPUArch

        # Column-major B admits the template (its outer stride K is 16-byte
        # aligned), while the odd N makes the output row pitch unaligned so
        # the template must fall back to pointer stores.
        B, M, N, K = 4, 128, 257, 128
        a = torch.randn((B, M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((B, N, K), dtype=torch.bfloat16, device=GPU_TYPE).mT

        with (
            fresh_cache(),
            mock.patch(
                "torch.xpu._utils.get_xpu_arch",
                return_value=XPUArch.Xe2,
            ),
            config.patch(
                {
                    "max_autotune": True,
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "bmm_xpu_persistent",
                }
            ),
        ):
            c_actual, code = run_and_get_code(
                torch.compile(lambda x, y: torch.bmm(x, y)), a, b
            )

        FileCheck().check("triton_tem_fused_bmm").check(
            "B_ROW_MAJOR : tl.constexpr = False"
        ).check("tl.load_tensor_descriptor").check("tl.store(out_ptr").run(code[0])
        FileCheck().check_not("tma_descriptor0.store([").run(code[0])
        torch.testing.assert_close(c_actual, torch.bmm(a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    def test_max_autotune_xpu_bmm_templates_rejects_odd_inner_dim(self):
        from torch.xpu._utils import XPUArch

        # Sliced bf16 operands with 16-byte aligned outer strides (96 * 2 = 192B)
        # but an odd logical K=89 (178B, not 4-byte aligned) must not select the
        # XPU descriptor bmm templates.
        B, M, N, K, K_STRIDE = 4, 128, 128, 89, 96
        a = torch.randn((B, M, K_STRIDE), dtype=torch.bfloat16, device=GPU_TYPE)[
            :, :, :K
        ]
        b = torch.randn((B, N, K_STRIDE), dtype=torch.bfloat16, device=GPU_TYPE).mT[
            :, :K, :
        ]
        all_choices: list[str] = []
        xpu_bmm_choices: list[str] = []

        def record_choices(choices):
            for choice in choices:
                all_choices.append(choice.name)
                if "bmm_xpu_" in choice.name:
                    xpu_bmm_choices.append(choice.name)
            return choices

        add_preprocessing_fn(record_choices)
        try:
            torch._dynamo.reset()
            with (
                fresh_cache(),
                mock.patch(
                    "torch.xpu._utils.get_xpu_arch",
                    return_value=XPUArch.Xe2,
                ),
                config.patch(
                    {
                        "max_autotune": True,
                        "triton.native_matmul": False,
                    }
                ),
            ):
                c_actual = torch.compile(lambda x, y: torch.bmm(x, y))(a, b)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        self.assertTrue(all_choices)
        self.assertEqual(xpu_bmm_choices, [])
        torch.testing.assert_close(c_actual, torch.bmm(a, b), atol=1e-2, rtol=1e-2)

        # Positive control: the same shape with 4-byte aligned K=K_STRIDE offers bmm_xpu_*.
        a_even = torch.randn((B, M, K_STRIDE), dtype=torch.bfloat16, device=GPU_TYPE)
        b_even = torch.randn((B, N, K_STRIDE), dtype=torch.bfloat16, device=GPU_TYPE).mT
        xpu_bmm_choices.clear()

        def record_positive(choices):
            for choice in choices:
                if "bmm_xpu_" in choice.name:
                    xpu_bmm_choices.append(choice.name)
            return choices[:1]

        add_preprocessing_fn(record_positive)
        try:
            torch._dynamo.reset()
            with (
                fresh_cache(),
                mock.patch(
                    "torch.xpu._utils.get_xpu_arch",
                    return_value=XPUArch.Xe2,
                ),
                config.patch(
                    {
                        "max_autotune": True,
                        "triton.native_matmul": False,
                    }
                ),
            ):
                torch.compile(lambda x, y: torch.bmm(x, y))(a_even, b_even)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        self.assertTrue(xpu_bmm_choices)

    @unittest.skipIf(GPU_TYPE != "xpu", "XPU mm templates")
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("template", ("bmm_xpu_persistent", "bmm_xpu_non_persistent"))
    def test_max_autotune_xpu_bmm_templates_block_k_fits_k(self, template: str):
        from torch.xpu._utils import XPUArch

        # Both pools hold BLOCK_K entries wider than this K. Such a block is all
        # zero-filled padding past K, so it is never offered.
        B, M, N, K = 8, 128, 256, 80
        a = torch.randn((B, M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((B, K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        descriptions: list[str] = []

        def record_choices(choices):
            for choice in choices:
                if choice.name.startswith("triton_bmm_"):
                    descriptions.append(choice.description)
            return choices

        add_preprocessing_fn(record_choices)
        try:
            torch._dynamo.reset()
            with (
                fresh_cache(),
                mock.patch(
                    "torch.xpu._utils.get_xpu_arch",
                    return_value=XPUArch.Xe2,
                ),
                config.patch(
                    {
                        "max_autotune": True,
                        "triton.native_matmul": False,
                        "test_configs.autotune_choice_name_regex": template,
                    }
                ),
            ):
                c_actual = torch.compile(lambda x, y: torch.bmm(x, y))(a, b)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        self.assertTrue(descriptions)
        block_ks = [
            int(m) for d in descriptions for m in re.findall(r"BLOCK_K=(\d+)", d)
        ]
        self.assertTrue(block_ks)
        self.assertFalse(
            [bk for bk in block_ks if bk > K],
            f"offered BLOCK_K wider than K={K}: {sorted(set(block_ks))}",
        )
        torch.testing.assert_close(c_actual, torch.bmm(a, b), atol=1e-2, rtol=1e-2)

    @fresh_cache()
    @requires_xpu
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("b_k_major", (False, True))
    @parametrize("epilogue", ("none", "relu", "add"))
    def test_max_autotune_xpu_grouped_mm_ragged(self, b_k_major: bool, epilogue: str):
        from torch.xpu._utils import XPUArch

        # Ragged groups end mid-tile, one is empty and one spans several M tiles;
        # the pinned GROUP_M > 1 choices cover the banded tile order.
        sizes = torch.tensor([100, 0, 1000, 3, 280], dtype=torch.int32, device=GPU_TYPE)
        offs = sizes.cumsum(0, dtype=torch.int32)
        G, M, N, K = len(sizes), int(offs[-1]), 512, 520
        a = torch.randn(M, K, dtype=torch.bfloat16, device=GPU_TYPE)
        if b_k_major:
            b = torch.randn(G, N, K, dtype=torch.bfloat16, device=GPU_TYPE).mT
        else:
            b = torch.randn(G, K, N, dtype=torch.bfloat16, device=GPU_TYPE)
        c = torch.randn(M, N, dtype=torch.bfloat16, device=GPU_TYPE)

        def grouped_mm(a, b, offs, c):
            out = torch._grouped_mm(a, b, offs=offs)
            if epilogue == "relu":
                return out.relu()
            if epilogue == "add":
                return out + c
            return out

        # The template is gated to Xe2+; force it so pre-Xe2 XPU CI runners cover it.
        with (
            mock.patch("torch.xpu._utils.get_xpu_arch", return_value=XPUArch.Xe2),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "benchmark_template_fusion": False,
                    "test_configs.autotune_choice_desc_regex": "GROUP_M=[2-9].*TMA_STORE=False",
                }
            ),
        ):
            out, code = run_and_get_code(torch.compile(grouped_mm), a, b, offs, c)

        FileCheck().check_count("def triton_", 1, exactly=True).run(code[0])
        self.assertEqual(out, grouped_mm(a, b, offs, c), atol=2e-1, rtol=2e-2)

    @fresh_cache()
    @requires_xpu
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("b_k_major", (False, True))
    @parametrize("epilogue", ("none", "relu", "add", "add_ptr", "add_discontig"))
    def test_max_autotune_xpu_grouped_mm_descriptor_store(
        self, b_k_major: bool, epilogue: str
    ):
        from torch.xpu._utils import XPUArch

        # M=4096 is a multiple of max_block("x") (4096), so with ragged groups
        # ending mid-tile this also verifies that constant-mask elision never
        # drops `xmask = xindex < m_end_offset` on pointer epilogue loads.
        if epilogue == "add_ptr":
            sizes = torch.tensor(
                [1000, 1100, 900, 1096], dtype=torch.int32, device=GPU_TYPE
            )
        else:
            sizes = torch.tensor(
                [100, 0, 257, 3, 280], dtype=torch.int32, device=GPU_TYPE
            )
        offs = sizes.cumsum(0, dtype=torch.int32)
        G, M, N, K = len(sizes), int(offs[-1]), 256, 520
        a = torch.randn(M, K, dtype=torch.bfloat16, device=GPU_TYPE)
        if b_k_major:
            b = torch.randn(G, N, K, dtype=torch.bfloat16, device=GPU_TYPE).mT
        else:
            b = torch.randn(G, K, N, dtype=torch.bfloat16, device=GPU_TYPE)
        c: torch.Tensor | None = None
        if epilogue in ("add", "add_ptr"):
            c = torch.randn(M, N, dtype=torch.bfloat16, device=GPU_TYPE)
        elif epilogue == "add_discontig":
            # Reshaping a discontiguous [5, 128, N] view folds xoffset into
            # xoffset // 128, exercising shape_override's pointer-load fallback.
            c = torch.randn(5, 136, N, dtype=torch.bfloat16, device=GPU_TYPE)[
                :, :128, :
            ]

        def grouped_mm(a, b, offs, c):
            out = torch._grouped_mm(a, b, offs=offs)
            if epilogue == "relu":
                return out.relu()
            if epilogue in ("add", "add_ptr"):
                return out + c
            if epilogue == "add_discontig":
                return out + c.reshape(M, N)
            return out

        # The template is gated to Xe2+; force it so pre-Xe2 XPU CI runners cover it.
        patch_cfg: dict[str, object] = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "benchmark_template_fusion": False,
            "test_configs.autotune_choice_desc_regex": "TMA_STORE=True",
        }
        if epilogue != "add_ptr":
            patch_cfg["triton.use_tensor_descriptor"] = True
        with (
            mock.patch("torch.xpu._utils.get_xpu_arch", return_value=XPUArch.Xe2),
            config.patch(patch_cfg),
        ):
            out, code = run_and_get_code(torch.compile(grouped_mm), a, b, offs, c)

        FileCheck().check_count("def triton_", 1, exactly=True).run(code[0])
        if epilogue == "add":
            FileCheck().check("make_tensor_descriptor(in_ptr").check_same(
                f"shape=[m_end_offset, {N}]"
            ).check_same(".load(").run(code[0])
        elif epilogue in ("add_ptr", "add_discontig"):
            self.assertNotIn("make_tensor_descriptor(in_ptr", code[0])
            FileCheck().check("xmask = xindex < m_end_offset").check(
                "tl.load(in_ptr"
            ).check_same("xmask").run(code[0])
        FileCheck().check("make_tensor_descriptor(out_ptr").check_same(
            f"shape=[m_end_offset, {N}]"
        ).check_same(".store(").run(code[0])
        self.assertEqual(out, grouped_mm(a, b, offs, c), atol=2e-1, rtol=2e-2)

    @fresh_cache()
    @requires_xpu
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize("single_row", (False, True))
    def test_max_autotune_xpu_grouped_mm_no_descriptor_store(self, single_row: bool):
        from torch.xpu._utils import XPUArch

        if single_row:
            # A single output row drops out of the store index.
            offs = torch.tensor([1, 1], dtype=torch.int32, device=GPU_TYPE)
            a = torch.randn(1, 64, dtype=torch.bfloat16, device=GPU_TYPE)
            b = torch.randn(2, 64, 256, dtype=torch.bfloat16, device=GPU_TYPE)
        else:
            # K-major B is descriptor-loadable, while the 14-byte output row pitch
            # rules out the descriptor store.
            offs = torch.tensor([100, 100, 357], dtype=torch.int32, device=GPU_TYPE)
            a = torch.randn(357, 64, dtype=torch.bfloat16, device=GPU_TYPE)
            b = torch.randn(3, 7, 64, dtype=torch.bfloat16, device=GPU_TYPE).mT
        names: list[str] = []
        descriptions: list[str] = []

        def record_choices(choices):
            names.extend(choice.name for choice in choices)
            descriptions.extend(choice.description for choice in choices)
            return choices

        add_preprocessing_fn(record_choices)
        try:
            with (
                mock.patch("torch.xpu._utils.get_xpu_arch", return_value=XPUArch.Xe2),
                config.patch(
                    {"max_autotune": True, "max_autotune_gemm_backends": "TRITON"}
                ),
            ):
                out = torch.compile(torch._grouped_mm)(a, b, offs=offs)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        self.assertTrue(any("triton_grouped_mm" in name for name in names))
        self.assertFalse([d for d in descriptions if "TMA_STORE=True" in d])
        self.assertEqual(out, torch._grouped_mm(a, b, offs=offs), atol=2e-1, rtol=2e-2)

    @fresh_cache()
    @requires_xpu
    @unittest.skipIf(not has_triton_stable_tma_api(), "Need tensor descriptors")
    @parametrize(
        "case",
        ("aligned", "odd_inner_padded", "a_offset", "b_offset", "b_batch_stride"),
    )
    def test_max_autotune_xpu_grouped_mm_unaligned_operand(self, case: str):
        from torch.xpu._utils import XPUArch

        # Triton does not check a descriptor's base on device, so an unaligned
        # storage offset or 3D batch stride must be rejected at admission, while
        # padded odd inner extents (16-byte aligned outer strides) are admitted.
        G, M = 4, 64
        K = 65 if case == "odd_inner_padded" else 64
        N = 128
        offs = torch.arange(M, (G + 1) * M, M, dtype=torch.int32, device=GPU_TYPE)
        start_a = 1 if case == "a_offset" else 0
        start_b = 1 if case == "b_offset" else 0
        a = torch.randn(G * M, 72, dtype=torch.bfloat16, device=GPU_TYPE)
        a = a[:, start_a : start_a + K]
        if case == "odd_inner_padded":
            b = torch.randn(G, N, 72, dtype=torch.bfloat16, device=GPU_TYPE)[
                :, :, :K
            ].mT
        else:
            b_raw = torch.randn(G * (K * N + 8), dtype=torch.bfloat16, device=GPU_TYPE)
            if case == "b_batch_stride":
                b = torch.as_strided(b_raw, size=(G, K, N), stride=(K * N + 4, N, 1))
            else:
                b = b_raw[start_b : start_b + G * K * N].view(G, K, N)

        with (
            mock.patch("torch.xpu._utils.get_xpu_arch", return_value=XPUArch.Xe2),
            config.patch(
                {"max_autotune": True, "max_autotune_gemm_backends": "TRITON"}
            ),
        ):
            if case in ("aligned", "odd_inner_padded"):
                out, code = run_and_get_code(
                    torch.compile(torch._grouped_mm), a, b, offs=offs
                )
                FileCheck().check("def triton_tem_fused__grouped_mm").check(
                    "a_desc = tl.make_tensor_descriptor"
                ).run(code[0])
                self.assertEqual(
                    out, torch._grouped_mm(a, b, offs=offs), atol=2e-1, rtol=2e-2
                )
            else:
                with self.assertRaisesRegex(
                    BackendCompilerFailed, "No choices exist for backend"
                ):
                    torch.compile(torch._grouped_mm)(a, b, offs=offs)

    def test_use_triton_tma_template_rejects_descriptor_shapes_exceeding_int32(self):
        from torch._inductor.utils import use_triton_tma_template

        int32_max = torch.iinfo(torch.int32).max
        mat1 = mock.Mock()
        mat1.get_size.return_value = [128, int32_max + 1]
        mat2 = mock.Mock()
        mat2.get_size.return_value = [int32_max + 1, 128]
        output_layout = mock.Mock()
        output_layout.size = [128, 128]

        with (
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch("torch._inductor.utils.can_use_tma", return_value=True),
        ):
            self.assertFalse(
                use_triton_tma_template(mat1, mat2, output_layout=output_layout)
            )

        mat1.get_size.return_value = [128, int32_max]
        mat2.get_size.return_value = [int32_max, 128]

        with (
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch("torch._inductor.utils.can_use_tma", return_value=True),
        ):
            self.assertTrue(
                use_triton_tma_template(mat1, mat2, output_layout=output_layout)
            )

    def test_descriptor_shape_fits_in_int32_uses_expected_guarding(self):
        from torch._inductor.utils import _descriptor_shape_fits_in_int32

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)
        size0 = sympy.Symbol("s0", integer=True, nonnegative=True)
        size1 = sympy.Symbol("s1", integer=True, nonnegative=True)
        condition = sympy.And(
            sympy.Le(size0, torch.iinfo(torch.int32).max),
            sympy.Le(size1, torch.iinfo(torch.int32).max),
        )

        with V.set_graph_handler(graph):
            with (
                mock.patch.object(
                    V.graph.sizevars, "statically_known_true", return_value=True
                ) as statically_known_true,
                mock.patch.object(
                    V.graph.sizevars, "guard_or_false", return_value=True
                ) as guard_or_false,
            ):
                self.assertTrue(
                    _descriptor_shape_fits_in_int32(
                        [128, size0, size1], add_guards=False
                    )
                )
                statically_known_true.assert_called_once_with(condition)
                guard_or_false.assert_not_called()

            with (
                mock.patch.object(
                    V.graph.sizevars, "statically_known_true", return_value=True
                ) as statically_known_true,
                mock.patch.object(
                    V.graph.sizevars, "guard_or_false", return_value=True
                ) as guard_or_false,
            ):
                self.assertTrue(
                    _descriptor_shape_fits_in_int32(
                        [128, size0, size1], add_guards=True
                    )
                )
                guard_or_false.assert_called_once_with(condition)
                statically_known_true.assert_not_called()

    def test_tma_descriptor_max_offset_fits_in_int32(self):
        from torch._inductor.utils import _tma_descriptor_max_offset_fits_in_int32

        # G=128, N=16384, K=5120: reported to overflow when selecting
        # the TMA grouped-mm path -- (G - 1) * (N * K) exceeds int32
        # even though G, N, and K each individually fit.
        mat = mock.Mock()
        mat.get_size.return_value = [128, 16384, 5120]
        mat.get_stride.return_value = [16384 * 5120, 5120, 1]
        self.assertFalse(_tma_descriptor_max_offset_fits_in_int32(mat))

        mat.get_size.return_value = [16, 16384, 5120]
        mat.get_stride.return_value = [16384 * 5120, 5120, 1]
        self.assertTrue(_tma_descriptor_max_offset_fits_in_int32(mat))

    def test_tma_descriptor_max_offset_fits_in_int32_uses_expected_guarding(self):
        from torch._inductor.utils import _tma_descriptor_max_offset_fits_in_int32

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)
        size0 = sympy.Symbol("s0", integer=True, nonnegative=True)
        stride0 = sympy.Symbol("st0", integer=True, nonnegative=True)
        mat = mock.Mock()
        mat.get_size.return_value = [size0]
        mat.get_stride.return_value = [stride0]
        condition = sympy.Le((size0 - 1) * stride0, torch.iinfo(torch.int32).max)

        with V.set_graph_handler(graph):
            with (
                mock.patch.object(
                    V.graph.sizevars, "statically_known_true", return_value=True
                ) as statically_known_true,
                mock.patch.object(
                    V.graph.sizevars, "guard_or_false", return_value=True
                ) as guard_or_false,
            ):
                self.assertTrue(
                    _tma_descriptor_max_offset_fits_in_int32(mat, add_guards=False)
                )
                statically_known_true.assert_called_once_with(condition)
                guard_or_false.assert_not_called()

            with (
                mock.patch.object(
                    V.graph.sizevars, "statically_known_true", return_value=True
                ) as statically_known_true,
                mock.patch.object(
                    V.graph.sizevars, "guard_or_false", return_value=True
                ) as guard_or_false,
            ):
                self.assertTrue(
                    _tma_descriptor_max_offset_fits_in_int32(mat, add_guards=True)
                )
                guard_or_false.assert_called_once_with(condition)
                statically_known_true.assert_not_called()

    @parametrize(
        "dtype,k_hint,expected,holds_at,fails_at",
        [
            # (dtype, K, takes TMA, a K the guards accept, a K they reject)
            (torch.float16, 512, True, 520, 513),
            (torch.float16, 513, False, 515, 520),  # aligned K recompiles to TMA
            (torch.float8_e4m3fn, 64, True, 48, 16),  # fp8 also needs K >= 32
            (torch.float8_e4m3fn, 16, False, 16, 64),
        ],
    )
    def test_can_use_tma_guards_requirements_not_sizes(
        self, dtype, k_hint, expected, holds_at, fails_at
    ):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import can_use_tma
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        m = shape_env.create_symbol(1024, ConstantSource("m"))
        k = shape_env.create_symbol(k_hint, ConstantSource("k"))
        graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))(), shape_env=shape_env)
        mat = mock.Mock()
        mat.get_size.return_value = [m, k]
        mat.get_stride.return_value = [k, 1]
        mat.get_dtype.return_value = dtype
        with (
            V.set_graph_handler(graph),
            mock.patch("torch.utils._triton.has_triton_tma_device", return_value=True),
        ):
            self.assertEqual(can_use_tma(mat, add_guards=True), expected)

        # Only the requirements are guarded: no size is specialized, M is free.
        guards = [g.expr for g in shape_env.guards]
        self.assertFalse(shape_env.replacements)
        self.assertFalse(any(m in g.free_symbols for g in guards))
        self.assertTrue(all(g.xreplace({k: holds_at}) for g in guards))
        self.assertFalse(all(g.xreplace({k: fails_at}) for g in guards))

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    @parametrize("aot", (False, True))
    def test_max_autotune_persistent_tma_dynamic(self, aot):
        from torch._inductor import aoti_compile_and_package, aoti_load_package, utils

        class Mm(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        can_use_tma, offered = utils.can_use_tma, []

        def spy(*args, **kwargs):
            offered.append(can_use_tma(*args, **kwargs))
            return offered[-1]

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "triton.enable_persistent_tma_matmul": True,
                    "triton.native_matmul": False,
                    # TLX blackwell_gemm_ws doesn't check K alignment, so it is
                    # wrong under AOTI with dynamic K; keep it out of this test.
                    "triton.tlx_mode": None,
                    # Without AOTI, TMA must be chosen (not just offered).
                    "test_configs.autotune_choice_name_regex": (
                        None if aot else "persistent_tma"
                    ),
                }
            ),
            mock.patch.object(utils, "can_use_tma", spy),
        ):
            if aot:
                # AOTI can't check at runtime that K is aligned, so no TMA.
                a = torch.randn(1024, 512, dtype=torch.float16, device=GPU_TYPE)
                b = torch.randn(512, 256, dtype=torch.float16, device=GPU_TYPE)
                k = torch.export.Dim("k", min=16, max=4096)
                shapes = {"a": {1: k}, "b": {0: k}}
                ep = torch.export.export(Mm(), (a, b), dynamic_shapes=shapes)
                fn = aoti_load_package(aoti_compile_and_package(ep))
                sizes = [(1024, 512), (1024, 513), (1024, 1000)]
            else:
                # M is not a TMA requirement, so any M reuses the TMA graph.
                cnt = CompileCounterWithBackend("inductor")
                fn = torch.compile(Mm(), backend=cnt)
                sizes = [(1024, 512), (777, 512), (33, 512)]
            for m, k in sizes:
                a = torch.randn(m, k, dtype=torch.float16, device=GPU_TYPE)
                b = torch.randn(k, 256, dtype=torch.float16, device=GPU_TYPE)
                torch._dynamo.mark_dynamic(a, 0)
                ref = a.double() @ b.double()
                self.assertEqual(fn(a, b).double(), ref, atol=1e-2, rtol=1e-2)
        self.assertEqual(offered and set(offered), {not aot})
        if not aot:
            self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    @parametrize("concat", (False, True))
    def test_max_autotune_persistent_tma_epilogue_load_guards_alignment(self, concat):
        # With the TMA store off, can_use_tma never checks N, so the epilogue
        # TMA load of c is the only thing relying on N being aligned. Its
        # alignment must be guarded: an unaligned N recompiles to a non-TMA load.
        # With concat, N is 2 * s0, which codegen precomputes into its own symbol.
        def f(a, b, c):
            if concat:
                b, c = torch.cat([b, b]), torch.cat([c, c], 1)
            return a @ b.t() + c

        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(f, backend=cnt)
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                "triton.enable_template_tma_store": False,
                "triton.enable_tma_load_for_template_epilogue": True,
                "benchmark_epilogue_fusion": False,
                "triton.native_matmul": False,
                "triton.tlx_mode": None,
                "test_configs.autotune_choice_name_regex": "persistent_tma",
            }
        ):
            for n in (32, 33) if concat else (64, 65):
                a = torch.randint(-2, 3, (512, 256), device=GPU_TYPE).half()
                b = torch.randint(-2, 3, (n, 256), device=GPU_TYPE).half()
                c = torch.randint(-2, 3, (512, n), device=GPU_TYPE).half()
                torch._dynamo.mark_dynamic(b, 0)
                torch._dynamo.mark_dynamic(c, 1)
                self.assertEqual(fn(a, b, c), f(a, b, c), atol=0, rtol=0)
        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    def test_max_autotune_persistent_tma_static_rejection_guards_nothing(self):
        # An unaligned dynamic K fails before b's static N=257 rejects TMA for
        # every input. Guarding the K failure would only recompile an aligned K
        # into the same non-TMA graph.
        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(lambda a, b: a @ b, backend=cnt)
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                "triton.native_matmul": False,
                "triton.tlx_mode": None,
            }
        ):
            for k in (513, 512):
                a = torch.randint(-2, 3, (256, k), device=GPU_TYPE).half()
                b = torch.randint(-2, 3, (k, 257), device=GPU_TYPE).half()
                torch._dynamo.mark_dynamic(a, 1)
                torch._dynamo.mark_dynamic(b, 0)
                self.assertEqual(fn(a, b), a @ b, atol=0, rtol=0)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    def test_max_autotune_persistent_tma_epilogue_load_negative_stride(self):
        # c.flip(0) has stride -N, hidden in a precomputed size when N is
        # dynamic. A tensor descriptor can't take a negative stride, so the
        # forced epilogue load must fall back to a plain load.
        def f(a, b, c):
            return a @ b.t() + c.flip(0)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                "triton.enable_template_tma_store": False,
                "triton.enable_tma_load_for_template_epilogue": True,
                "triton.transpose_discontiguous_tensor_descriptor": False,
                "benchmark_epilogue_fusion": False,
                "triton.native_matmul": False,
                "triton.tlx_mode": None,
                "test_configs.autotune_choice_name_regex": "persistent_tma",
            }
        ):
            a = torch.randint(-2, 3, (512, 256), device=GPU_TYPE).half()
            b = torch.randint(-2, 3, (64, 256), device=GPU_TYPE).half()
            c = torch.randint(-2, 3, (512, 64), device=GPU_TYPE).half()
            torch._dynamo.mark_dynamic(b, 0)
            torch._dynamo.mark_dynamic(c, 1)
            self.assertEqual(torch.compile(f)(a, b, c), f(a, b, c), atol=0, rtol=0)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    def test_max_autotune_persistent_tma_rejection_guards_only_failure(self):
        # An aligned K passes before an unaligned N rejects TMA. Only the N
        # requirement may be guarded: a later unaligned K gets the same non-TMA
        # graph, so it must not recompile.
        from torch._inductor import utils

        can_use_tma, offered = utils.can_use_tma, []

        def spy(*args, **kwargs):
            offered.append(can_use_tma(*args, **kwargs))
            return offered[-1]

        cnt = CompileCounterWithBackend("inductor")
        fn = torch.compile(lambda a, b: a @ b, backend=cnt)
        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "triton.enable_persistent_tma_matmul": True,
                    "triton.native_matmul": False,
                    "triton.tlx_mode": None,
                }
            ),
            mock.patch.object(utils, "can_use_tma", spy),
        ):
            for k, n in [(512, 257), (513, 259)]:
                a = torch.randn(256, k, dtype=torch.float16, device=GPU_TYPE)
                b = torch.randn(k, n, dtype=torch.float16, device=GPU_TYPE)
                torch._dynamo.mark_dynamic(a, 1)
                torch._dynamo.mark_dynamic(b, 0)
                torch._dynamo.mark_dynamic(b, 1)
                ref = a.double() @ b.double()
                self.assertEqual(fn(a, b).double(), ref, atol=1e-2, rtol=1e-2)
        self.assertEqual(offered and set(offered), {False})
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm_persistent(
        self,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
    ):
        def mm(a, b):
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)

            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T

            return torch.mm(a, b)

        M, N, K = 21, 31, 11
        a = (
            torch.randn(*((K, M) if a_transposed else (M, K)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        b = (
            torch.randn(*((N, K) if b_transposed else (K, N)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "mm_persistent",
            }
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=dynamic), a, b)
            c_expected = mm(a, b)

        # Verify that we are using the non-TMA persistent implementation
        FileCheck().check("triton_tem_fused_mm").check("NUM_SMS").run(code[0])

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_addmm_persistent(
        self,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
    ):
        def addmm(x, a, b):
            x = x.repeat(8)
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)

            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T

            return torch.addmm(x, a, b)

        M, N, K = 21, 31, 11
        a = (
            torch.randn(*((K, M) if a_transposed else (M, K)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        b = (
            torch.randn(*((N, K) if b_transposed else (K, N)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        x = torch.randn(N).to(torch.float16).to(GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "mm_persistent",
            }
        ):
            c_actual, code = run_and_get_code(
                torch.compile(addmm, dynamic=dynamic), x, a, b
            )
            c_expected = addmm(x, a, b)

        # Verify that we are using the non-TMA persistent implementation
        FileCheck().check("triton_tem_fused_addmm").check("NUM_SMS").run(code[0])

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    def test_max_autotune_persistent_tma_workspace_reuse(self):
        """
        Test that make_kernel_render creates unique workspace names.

        This test patches get_tma_workspace_arg to return the same WorkspaceArg
        instance, simulating the bug condition where templates share workspace_arg.
        The fix in make_kernel_render should create a new WorkspaceArg with a
        unique name for each kernel, preventing self-assignment bugs like
        'workspace_X = workspace_X; del workspace_X'.
        """
        from torch._inductor.codegen.common import WorkspaceZeroMode

        def three_same_shape_matmuls(a, b, c, d, e, f):
            x = torch.mm(a, b)
            y = torch.mm(c, d)
            z = torch.mm(e, f)
            return x, y, z

        M, K, N = 4608, 2048, 7040

        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.bfloat16)

        mm_tma_heuristic = CUDAPersistentTMATemplateConfigHeuristic()
        mm_heuristic = CUDAMMTemplateConfigHeuristic()

        original_tma_configs = mm_tma_heuristic.mm_configs
        original_mm_configs = mm_heuristic.mm_configs

        # Create a single WorkspaceArg to be returned by all calls
        shared_workspace_arg = WorkspaceArg(
            count=1024,
            zero_mode=WorkspaceZeroMode.UNINITIALIZED,
            device=torch.device(GPU_TYPE),
            outer_name="shared_workspace",
        )

        def mock_get_tma_workspace_arg(*args, **kwargs):
            return shared_workspace_arg

        try:
            # Force only TMA template by clearing non-TMA configs
            mm_heuristic.mm_configs = []

            # Use a single TMA config to ensure deterministic behavior
            mm_tma_heuristic.mm_configs = [GemmConfig(128, 128, 64, 4, 8, group_m=8)]

            with (
                config.patch(
                    {
                        "max_autotune_gemm": True,
                        "max_autotune_gemm_backends": "TRITON",
                        "triton.enable_persistent_tma_matmul": True,
                    }
                ),
                fresh_cache(),
                patch(
                    "torch._inductor.heuristics.template.triton.get_tma_workspace_arg",
                    mock_get_tma_workspace_arg,
                ),
            ):
                torch._dynamo.reset()
                compiled_fn = torch.compile(
                    three_same_shape_matmuls, mode="max-autotune-no-cudagraphs"
                )

                _, _ = run_and_get_code(compiled_fn, a, b, a, b, a, b)

        finally:
            mm_tma_heuristic.mm_configs = original_tma_configs
            mm_heuristic.mm_configs = original_mm_configs

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    def test_workspace_size_bytes_accounts_for_dtype(self):
        """workspace sizes passed to benchmark request must be in bytes, not elements."""
        import sympy

        from torch._inductor.codegen.common import WorkspaceZeroMode
        from torch._inductor.utils import get_dtype_size

        count = 1024
        dtype = torch.float32
        expected_bytes = count * get_dtype_size(dtype)

        fake_ws = WorkspaceArg(
            count=sympy.Integer(count),
            zero_mode=WorkspaceZeroMode.UNINITIALIZED,
            device=torch.device(GPU_TYPE),
            outer_name="test_ws",
            dtype=dtype,
        )

        captured_sizes = []
        orig_init = TritonBenchmarkRequest.__init__

        def spy_init(self, *args, **kwargs):
            captured_sizes.extend(size for size, _ in kwargs.get("workspace_specs", ()))
            orig_init(self, *args, **kwargs)

        M, K, N = 64, 64, 64
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.bfloat16)

        mm_tma_heuristic = CUDAPersistentTMATemplateConfigHeuristic()
        mm_heuristic = CUDAMMTemplateConfigHeuristic()
        original_tma_configs = mm_tma_heuristic.mm_configs
        original_mm_configs = mm_heuristic.mm_configs

        try:
            mm_heuristic.mm_configs = []
            mm_tma_heuristic.mm_configs = [GemmConfig(128, 128, 64, 4, 8, group_m=8)]

            with (
                config.patch(
                    {
                        "max_autotune_gemm": True,
                        "max_autotune_gemm_backends": "TRITON",
                        "triton.enable_persistent_tma_matmul": True,
                    }
                ),
                fresh_cache(),
                patch(
                    "torch._inductor.heuristics.template.triton.get_tma_workspace_arg",
                    return_value=fake_ws,
                ),
                patch.object(TritonBenchmarkRequest, "__init__", spy_init),
            ):
                torch._dynamo.reset()
                torch.compile(torch.mm, mode="max-autotune-no-cudagraphs")(a, b)

        finally:
            mm_tma_heuristic.mm_configs = original_tma_configs
            mm_heuristic.mm_configs = original_mm_configs

        ws_sizes = captured_sizes
        self.assertTrue(len(ws_sizes) > 0, "No workspace benchmark requests created")
        for size in ws_sizes:
            self.assertEqual(size, expected_bytes)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "Hopper-style mm_persistent_tma template is shadowed by the Blackwell warp-specialized TMA template on data-center Blackwell.",
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm_persistent_tma_strided(
        self,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
    ):
        def mm(a, b):
            # TMA requires 16-byte alignment: here we repeat the dims
            # by the factor of 8, as float16 is 2-byte. All dims are
            # repeated due to the possible transpositions below.
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)
            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T

            return torch.mm(a, b)

        def next_multiple_16(a: int) -> int:
            return ((a + 15) // 16) * 16

        M, N, K = 21, 31, 11
        a_shape = (K, M) if a_transposed else (M, K)
        a_stride = (
            (next_multiple_16(M), 1) if a_transposed else (next_multiple_16(K), 1)
        )
        a = torch.empty_strided(a_shape, a_stride, dtype=torch.float16).to(GPU_TYPE)
        a[:] = torch.randn(a_shape, dtype=torch.float16)
        a = a.to(GPU_TYPE)
        b_shape = (N, K) if b_transposed else (K, N)
        b_stride = (
            (next_multiple_16(K), 1) if a_transposed else (next_multiple_16(N), 1)
        )
        b = torch.empty_strided(b_shape, b_stride, dtype=torch.float16)
        b[:] = torch.randn(b_shape, dtype=torch.float16)
        b = b.to(GPU_TYPE)
        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
            }
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=dynamic), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)
        # Verify that we are using a TMA implementation
        # depending on whether we're using the experimental API, we check for a different string
        check_str = "triton.language.extra.cuda.experimental_device_tensormap_create2d"
        if has_triton_stable_tma_api():
            check_str = "triton.language.make_tensor_descriptor"
        FileCheck().check("triton_tem_fused_mm").check(check_str).run(code[0])

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="Covered by XPU TMA")
    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm_persistent_tma_illegal_alignment(self, dynamic):
        def mm(a, b):
            return torch.mm(a, b)

        M, N, K = 21, 31, 11
        a = torch.randn(M, K).to(torch.float16).to(GPU_TYPE)
        b = torch.randn(K, N).to(torch.float16).to(GPU_TYPE)

        with (
            self.assertRaises(BackendCompilerFailed) as context,
            config.patch(
                {
                    "max_autotune": True,
                    "triton.enable_persistent_tma_matmul": "1",
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
                }
            ),
        ):
            torch.compile(mm, dynamic=dynamic)(a, b)

        # Lowering to the persistent+TMA Triton template should be skipped
        # if any of the input inner dims are not 16-byte aligned. As a result,
        # given the config flags above, we should have no choices left.
        self.assertIn("NoValidChoicesError", str(context.exception))

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm_persistent_tma_illegal_output_alignment(
        self, dynamic
    ):
        def mm(a, b, out):
            torch.mm(a, b, out=out)
            return out

        M, N, K = 21, 31, 32
        a = torch.empty_strided((M, K), (K, 1), dtype=torch.float16, device=GPU_TYPE)
        a[:] = torch.randn((M, K), dtype=torch.float16)
        b = torch.empty_strided((K, N), (1, K), dtype=torch.float16, device=GPU_TYPE)
        b[:] = torch.randn((K, N), dtype=torch.float16)
        # allocate an output with a stride not divisible by 16, so it can't satisfy TMA alignment checks.
        out = torch.empty_strided((M, N), (N, 1), dtype=torch.float16, device=GPU_TYPE)

        with (
            self.assertRaises(BackendCompilerFailed) as context,
            config.patch(
                {
                    "max_autotune": True,
                    "triton.enable_persistent_tma_matmul": "1",
                    "triton.native_matmul": False,
                    "triton.enable_template_tma_store": True,
                    "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
                }
            ),
        ):
            torch.compile(mm, dynamic=dynamic)(a, b, out)

        # Lowering to the persistent+TMA Triton template should be skipped
        # since the output doesn't have a stride of 1 in any dim
        self.assertIn("NoValidChoicesError", str(context.exception))

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    def test_max_autotune_regular_mm_tma_dynamic_outer_dim(self):
        def mm(a, b):
            return torch.mm(a, b)

        M, N, K = 21, 31, 11
        a = torch.randn(M, K).to(torch.float16).to(GPU_TYPE)
        b = torch.randn(K, N).to(torch.float16).to(GPU_TYPE)

        # TMA requires 16-byte alignment: here we repeat the dims
        # by the factor of 8, as float16 is 2-byte. All dims are
        # repeated due to the possible transpositions below.
        a = a.repeat(8, 8)
        b = b.repeat(8, 8)

        torch._dynamo.maybe_mark_dynamic(a, 0)

        choice_name_regex = (
            "blackwell_ws_persistent_tma"
            if has_datacenter_blackwell_tma_device()
            else "mm_persistent_tma"
        )

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": choice_name_regex,
            }
        ):
            c_actual = torch.compile(mm)(a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "Hopper-style mm_persistent_tma template is shadowed by the Blackwell warp-specialized TMA template on data-center Blackwell.",
    )
    def test_persistent_tma_epilogue_fusion_store_cache(self):
        # Regression test: when epilogue fusion runs with TMA store, the
        # store_cache must be updated so that a subsequent epilogue load from
        # the same buffer hits the cache. Otherwise remove_kernel_local_buffers
        # strips the buffer pointer from the kernel signature, causing a
        # NameError at Triton compile time.
        def f(a, b):
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)
            mm = torch.mm(a, b)
            return mm.relu()

        M, N, K = 21, 31, 11
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "epilogue_fusion": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "triton.enable_template_tma_store": True,
                "triton.disallow_failing_autotune_kernels_TESTING_ONLY": True,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
            }
        ):
            actual = torch.compile(f)(a, b)
            expected = f(a, b)

        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm_zero_size_input(self, dynamic: bool):
        """
        Make sure autotuning mm with zero-size input works without crashes.
        """

        def mm(a, b):
            a = torch.sin(a)
            return a @ b

        a = torch.randn(0, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)

        with config.patch({"max_autotune": True}):
            torch.compile(mm, dynamic=dynamic)(a, b)

    @parametrize("beta", (0, 1))
    def test_addmm_0d_bias_max_autotune(self, beta):
        torch._dynamo.reset()
        bias = torch.tensor(0.5)
        x = torch.randn(2, 2)
        y = torch.randn(2, 2)

        eager_out = torch.addmm(bias, x, y, beta=beta)
        with config.patch({"max_autotune": True, "max_autotune_gemm": True}):
            compiled_out = torch.compile(torch.addmm)(bias, x, y, beta=beta)

        self.assertEqual(compiled_out, eager_out)

    @parametrize("beta", (0, 1))
    @config.patch(
        {
            "max_autotune": True,
            "test_configs.force_extern_kernel_in_multi_template": True,
            "triton.native_matmul": False,
        }
    )
    def test_addmm_strided_bias_extern_fallback(self, beta):
        # A strided bias makes realize_inputs copy it.
        bias = torch.randn(64, device=GPU_TYPE)[::2]
        x = torch.randn(16, 8, device=GPU_TYPE)
        y = torch.randn(8, 32, device=GPU_TYPE)

        compiled_out, code = run_and_get_code(
            torch.compile(torch.addmm), bias, x, y, beta=beta
        )

        self.assertEqual(compiled_out, torch.addmm(bias, x, y, beta=beta))
        addmm_call = (
            f"aoti_torch_{GPU_TYPE}_addmm_out"
            if config.cpp_wrapper
            else "extern_kernels.addmm"
        )
        FileCheck().check(addmm_call).run(code[0])

    @fresh_cache()
    def test_addmm_1d_bias_no_reinterpret_tensor(self):
        """
        Verify that aten addmm with 1D bias does not wrap bias in reinterpret_tensor.
        This ensures cublasLt uses its optimized bias epilogue (requires dim==1).
        """

        def addmm(x, a, b):
            return torch.addmm(x, a, b)

        x = torch.randn(100).to(GPU_TYPE)
        a = torch.randn(100, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)

        extern_bias_shape = None
        original_bmreq_init = ExternKernelBenchmarkRequest.__init__

        def tracking_bmreq_init(self, *args, **kwargs):
            nonlocal extern_bias_shape
            original_bmreq_init(self, *args, **kwargs)
            extern_bias_shape = tuple(self.input_tensor_meta[0].sizes)

        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "test_configs.max_mm_configs": 1,
                }
            ),
            mock.patch.object(
                AlgorithmSelectorCache,
                "benchmark_choice",
                mock_benchmark_choice_wrapper(aten_time=0.1, triton_time=1.0),
            ),
            mock.patch(
                "torch._inductor.autotune_process.run_autotune_in_subprocess",
                mock_benchmark_choice_wrapper(aten_time=0.1, triton_time=1.0),
            ),
            mock.patch.object(
                ExternKernelBenchmarkRequest,
                "__init__",
                tracking_bmreq_init,
            ),
        ):
            Y_compiled, code = run_and_get_code(torch.compile(addmm), x, a, b)
            Y = addmm(x, a, b)
            torch.testing.assert_close(Y_compiled, Y, atol=1e-2, rtol=1e-2)

            # Verify addmm is called without reinterpret_tensor on bias
            FileCheck().check("addmm").run(code[0])
            self.assertNotIn("addmm(reinterpret_tensor", code[0])

            self.assertEqual((100,), extern_bias_shape)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "Hopper-style mm_persistent_tma template is shadowed by the Blackwell warp-specialized TMA template on data-center Blackwell; covered by test_max_autotune_blackwell.py",
    )
    @skipIfXpu(msg="XPU TMA requires contiguous last dimension")
    @parametrize("a_transposed", (False, True))
    @parametrize("b_transposed", (False, True))
    @parametrize("dynamic", (False, True))
    @parametrize("tma_store", (False, True))
    def test_max_autotune_addmm_persistent_tma(
        self,
        a_transposed: bool,
        b_transposed: bool,
        dynamic: bool,
        tma_store: bool,
    ):
        def addmm(x, a, b):
            # TMA requires 16-byte alignment: here we repeat the dims
            # by the factor of 8, as float16 is 2-byte. All dims are
            # repeated due to the possible transpositions below.
            x = x.repeat(8)
            a = a.repeat(8, 8)
            b = b.repeat(8, 8)

            if a_transposed:
                a = a.T
            if b_transposed:
                b = b.T

            return torch.addmm(x, a, b)

        M, N, K = 21, 31, 11
        a = (
            torch.randn(*((K, M) if a_transposed else (M, K)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        b = (
            torch.randn(*((N, K) if b_transposed else (K, N)))
            .to(torch.float16)
            .to(GPU_TYPE)
        )
        x = torch.randn(N).to(torch.float16).to(GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "triton.enable_template_tma_store": tma_store,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
            }
        ):
            c_actual, code = run_and_get_code(
                torch.compile(addmm, dynamic=dynamic), x, a, b
            )
            c_expected = addmm(x, a, b)

        if has_triton_stable_tma_api():
            make_desc_api = "triton.language.make_tensor_descriptor"
            read_api = "tl.load_tensor_descriptor"
            if tma_store:
                # Note: The tma_descriptor0 is generated by the kernel. If the
                # code generation process changes this could change.
                write_api = "tma_descriptor0.store"
            else:
                write_api = "tl.store"
        else:
            make_desc_api = (
                "triton.language.extra.cuda.experimental_device_tensormap_create2d"
            )
            read_api = "tl._experimental_descriptor_load"
            # TMA store is not supported with the experimental API
            write_api = "tl.store"

        # Verify that we are using a TMA implementation
        FileCheck().check("triton_tem_fused_addmm").check(make_desc_api).check(
            read_api
        ).check(write_api).run(code[0])

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @skipIfXpu(msg="Covered by XPU TMA")
    @parametrize("dynamic", (False, True))
    def test_max_autotune_addmm_persistent_tma_illegal_alignment(self, dynamic):
        def addmm(x, a, b):
            return torch.addmm(x, a, b)

        M, N, K = 21, 31, 11
        a = torch.randn(M, K).to(torch.float16).to(GPU_TYPE)
        b = torch.randn(K, N).to(torch.float16).to(GPU_TYPE)
        x = torch.randn(N).to(torch.float16).to(GPU_TYPE)

        with (
            self.assertRaises(BackendCompilerFailed) as context,
            config.patch(
                {
                    "max_autotune": True,
                    "triton.enable_persistent_tma_matmul": "1",
                    "triton.native_matmul": False,
                    "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
                }
            ),
        ):
            torch.compile(addmm, dynamic=dynamic)(x, a, b)

        # Lowering to the persistent+TMA Triton template should be skipped
        # if any of the input inner dims are not 16-byte aligned. As a result,
        # given the config flags above, we should have no choices left.
        self.assertIn("NoValidChoicesError", str(context.exception))

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    def test_max_autotune_addmm_tma_dynamic_outer_dim(self):
        def addmm(x, a, b):
            return torch.addmm(x, a, b)

        M, N, K = 21, 31, 11
        a = torch.randn(M, K).to(torch.float16).to(GPU_TYPE)
        b = torch.randn(K, N).to(torch.float16).to(GPU_TYPE)
        x = torch.randn(N).to(torch.float16).to(GPU_TYPE)

        # TMA requires 16-byte alignment: here we repeat the dims
        # by the factor of 8, as float16 is 2-byte. All dims are
        # repeated due to the possible transpositions below.
        x = x.repeat(8)
        a = a.repeat(8, 8)
        b = b.repeat(8, 8)

        torch._dynamo.maybe_mark_dynamic(a, 0)

        choice_name_regex = (
            "blackwell_ws_persistent_tma"
            if has_datacenter_blackwell_tma_device()
            else "mm_persistent_tma"
        )

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": choice_name_regex,
            }
        ):
            c_actual = torch.compile(addmm)(x, a, b)
            c_expected = addmm(x, a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    @fresh_cache()
    @skipIfXpu(msg="XPU doesn't support sm carveout")
    @unittest.skipIf(TEST_WITH_ROCM, "ROCm doesn't support sm carveout")
    @unittest.skipIf(IS_WINDOWS, "Windows doesn't support persistent TMA")
    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(), "B200 doesn't support sm carveout"
    )
    @parametrize("carveout", (None, 0, 27))
    @parametrize("op", ("mm", "scaled_mm"))
    def test_honor_sm_carveout_with_triton_tma(self, carveout, op: str):
        def mm_func(a, b):
            return torch.mm(a, b)

        def scaled_mm(
            a,
            b,
            scale_a,
            scale_b,
        ):
            return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)

        # Create large matrices to ensure we use all possible sms
        size = 2560
        a = torch.randn(size, size, device=GPU_TYPE, dtype=torch.bfloat16)
        b = (
            torch.randn(size, size, device=GPU_TYPE, dtype=torch.bfloat16)
            .transpose(0, 1)
            .contiguous()
            .transpose(0, 1)
        )
        scale_a = torch.tensor(1, dtype=torch.float32, device=GPU_TYPE)
        scale_b = torch.tensor(1, dtype=torch.float32, device=GPU_TYPE)

        args = (
            (a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn), scale_a, scale_b)
            if op == "scaled_mm"
            else (a, b)
        )
        func = scaled_mm if op == "scaled_mm" else mm_func

        # Set the specified carveout value
        torch._C._set_sm_carveout_experimental(carveout)
        if carveout is None:
            self.assertIsNone(torch._C._get_sm_carveout_experimental())
        else:
            self.assertEqual(torch._C._get_sm_carveout_experimental(), carveout)

        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": True,
                "triton.native_matmul": False,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": "tma",
            }
        ):
            compiled_mm = torch.compile(func, mode="max-autotune-no-cudagraphs")
            compiled_mm(*args)  # Warm-up compilation

            with tempfile.NamedTemporaryFile() as f:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    # Run with the specified carveout
                    compiled_mm(*args)

                # Export trace and analyze results
                prof.export_chrome_trace(f.name)

                # Extract grid sizes from the trace events for TMA kernels
                kernel_name = "triton_tem_fused"
                with open(f.name) as file:
                    kernel_events = [
                        {
                            "grid": evt.get("args", {}).get("grid", []),
                            "grid_size": math.prod(evt.get("args", {}).get("grid", [])),
                        }
                        for evt in json.load(file)["traceEvents"]
                        if evt.get("cat", "") == "kernel"
                        and kernel_name in evt.get("name", "").lower()
                    ]

                # We should have exactly 1 kernel event for this run
                self.assertEqual(
                    len(kernel_events),
                    1,
                    lambda msg: f"{msg}\nExpected exactly 1 kernel event, but got {len(kernel_events)}",
                )

                # Check that grid size matches expected values based on carveout
                expected_grid_size = None
                max_grid_size = torch.cuda.get_device_properties(
                    "cuda"
                ).multi_processor_count
                careveout = 0 if carveout is None else carveout
                expected_grid_size = max_grid_size - careveout

                self.assertEqual(
                    kernel_events[0]["grid_size"],
                    expected_grid_size,
                    lambda msg: f"{msg}\nGrid size {kernel_events[0]['grid_size']} doesn't match {expected_grid_size} for carveout={carveout}",
                )

    @parametrize("dynamic", (False, True))
    def test_max_autotune_addmm_zero_size_input(self, dynamic):
        """
        Make sure autotuning addmm with zero-size input works without crashes.
        """

        def addmm(x, a, b):
            return torch.addmm(x, a, b)

        x = torch.randn(100).to(GPU_TYPE)
        a = torch.randn(0, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)
        with config.patch({"max_autotune": True}):
            torch.compile(addmm, dynamic=dynamic)(x, a, b)

    @parametrize("dynamic", (False, True))
    def test_max_autotune_addmm_unrealized_view_bias(self, dynamic):
        """
        Make sure autotuning addmm with an unrealized view-class bias
        (here a PermuteView over a fused Pointwise) works without crashes.
        """

        def fn(x, a, b):
            return torch.addmm((x * 2.0).transpose(0, 1), a, b)

        x = torch.randn(8, 8).to(GPU_TYPE)
        a = torch.randn(8, 16).to(GPU_TYPE)
        b = torch.randn(16, 8).to(GPU_TYPE)
        with config.patch({"max_autotune": True}):
            torch.compile(fn, dynamic=dynamic)(x, a, b)

    @parametrize("op", [torch.addmm, torch.baddbmm])
    def test_max_autotune_zero_beta_drops_nan_bias(self, op):
        def fn(x, a, b):
            return op(x, a, b, beta=0, alpha=0.5)

        shape = (64, 64) if op is torch.addmm else (2, 64, 64)
        x = torch.full((64,), float("nan"), device=GPU_TYPE)
        a = torch.randn(shape, device=GPU_TYPE)
        b = torch.randn(shape, device=GPU_TYPE)
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.native_matmul": False,
            }
        ):
            out = torch.compile(fn)(x, a, b)
        self.assertFalse(out.isnan().any())
        self.assertEqual(out, fn(x, a, b), atol=1e-2, rtol=1e-2, equal_nan=False)

    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_autotune_conv1x1(self, search_space):
        # Assuming input has 3 channels and we want to produce 16 channels as output
        conv1x1 = (
            torch.nn.Conv2d(in_channels=3, out_channels=16, kernel_size=1)
            .to(memory_format=torch.channels_last)
            .to(GPU_TYPE)
        )

        # Example input tensor: batch size = 4, channels = 3, height = 32, width = 32
        # The memory format is set to `channels_last`
        input_tensor = (
            torch.randn(4, 3, 32, 32)
            .contiguous(memory_format=torch.channels_last)
            .to(GPU_TYPE)
        )

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "max_autotune_conv_backends": "TRITON",
                "max_autotune_gemm_search_space": search_space,
            }
        ):

            @torch.compile()
            def foo(mod, x):
                return mod(x)

            with torch.no_grad():
                out, code = run_and_get_code(foo, conv1x1, input_tensor)

            FileCheck().check_not("extern_kernels.convolution").run(code[0])
            self.assertEqual(conv1x1(input_tensor), out, atol=1e-2, rtol=0)

    @fresh_cache()
    @config.patch(max_autotune=True, max_fusion_size=2)
    def test_jit_fusion_matches_aot_fusion(self):
        # In this example, AOTInductor's JIT-compile will fuse(buf1, buf2) due
        # to proximity, we want to make sure AOT-compile pass does the same.
        # AOT could do fuse(buf2, buf4) instead if buf3 was pushed to the end
        # of the V.graph.buffers list because fuse(buf2, buf4) would have a
        # better proximity score than fuse(buf1, buf2). This scenario is possible
        # since finalizing MultiTemplateBuffers needs to replace buffers.
        def fn(x, number):
            buf0 = x + x
            buf1 = number.item()
            buf2 = x * x
            buf3 = x @ x  # MultiTemplateBuffer
            buf4 = x**2
            return buf0, buf1, buf2, buf3, buf4

        inputs = (
            torch.rand([256, 256], device=GPU_TYPE),
            torch.tensor(3, device=GPU_TYPE),
        )
        torch._export.aot_compile(fn, args=inputs)

    def test_cat_addmm(self):
        def fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
            return torch.cat(
                [
                    torch.addmm(a, b, c),
                    torch.addmm(b, c, a),
                ],
                1,
            )

        args = [
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        ]
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "Triton",
            }
        ):
            expected = fn(*args)
            actual = torch.compile(fn)(*args)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    @config.patch(
        benchmark_kernel=True,
        fallback_random=True,
        max_autotune_gemm=True,
    )
    @parametrize("device", ("cpu", GPU_TYPE))
    def test_matmul_dropout(self, device):
        def fwd(a, b):
            x = a @ b
            x = torch.nn.functional.dropout(x, 0.1)
            return x

        def fn(a, b):
            x = fwd(a, b).sum()
            x.backward()
            return a.grad

        N = 128
        a = torch.randn(N, N, device=device, requires_grad=True)
        b = torch.randn(N, N, device=device)

        opt_fn = torch.compile(fn)
        reset_rng_state()
        ref = fn(a, b)
        reset_rng_state()
        act = opt_fn(a, b)

        if N <= 8:
            print(f"ref\n{ref}\nact\n{act}")
        torch.testing.assert_close(ref, act, atol=1e-1, rtol=1e-1)

    @config.patch(
        max_autotune_gemm=True,
    )
    @unittest.skipIf(
        getattr(torch, GPU_TYPE).device_count() < 2,
        "Need at least 2 devices for this test",
    )
    def test_autotune_device_guard(self):
        x = torch.randn(1024, 1024, device=f"{GPU_TYPE}:1")
        y = torch.randn(1024, 1024, device=f"{GPU_TYPE}:1")

        def f(x, y):
            return x @ y

        with fresh_cache():
            act = torch.compile(f)(x, y)
        ref = f(x, y)
        self.assertTrue(torch.allclose(act, ref, atol=4 * 1e-3, rtol=4 * 1e-3))

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/179777")
    @config.patch(max_autotune=True)
    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    @parametrize("kernel_size", (1, 3))
    def test_empty_conv_input(self, search_space, kernel_size):
        x = torch.randn(0, 256, 14, 14, device=GPU_TYPE)
        weight = torch.randn(256, 256, kernel_size, kernel_size, device=GPU_TYPE)

        def f(x, weight):
            return torch.convolution(
                x,
                weight,
                bias=None,
                stride=[1, 1],
                padding=[0, 0],
                dilation=[1, 1],
                transposed=False,
                output_padding=[0, 0],
                groups=1,
            )

        with config.patch({"max_autotune_gemm_search_space": search_space}):
            opt_f = torch.compile(f)
            ref = f(x, weight)
            act = opt_f(x, weight)
            self.assertTrue(torch.allclose(ref, act, atol=4 * 1e-3, rtol=4 * 1e-3))

    @config.patch(max_autotune_gemm_backends="TRITON")
    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_baddmm(self, search_space):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(64, 64, 192, dtype=torch.float16)
                )
                self.bias = torch.nn.Parameter(
                    torch.randn(64, 1, 192, dtype=torch.float16)
                )

            def forward(self, x):
                return torch.ops.aten.baddbmm.default(self.bias, x, self.weight)

        x = torch.randn(
            64, 2048, 64, dtype=torch.float16, requires_grad=False, device=GPU_TYPE
        )
        mod = M().to(GPU_TYPE)

        with config.patch({"max_autotune_gemm_search_space": search_space}):
            m_c = torch.compile(mode="max-autotune")(mod)
            out, code = run_and_get_code(m_c, x)
            self.assertEqual(out, mod(x), atol=2e-3, rtol=2e-3)

            if not config.triton.native_matmul:
                FileCheck().check("triton_tem_fused_baddbmm").run(code[0])

    @config.patch(max_autotune=True)
    def test_conv1x1_with_free_symbols(self):
        """
        Make sure there is no exception due to free symbols.
        """
        conv = nn.Conv2d(
            3, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=False
        ).to(device=GPU_TYPE)

        @torch.compile
        def f(x, y, z):
            h = y.nonzero().size(0)
            w = z.nonzero().size(0)
            x = x[:, :, :h, :w]
            x = conv(x)
            return x

        x = torch.randn(4, 3, 224, 224).to(
            memory_format=torch.channels_last, device=GPU_TYPE
        )
        for _ in range(2):
            y = torch.randint(0, 10, (224,)).to(device=GPU_TYPE)
            z = torch.randint(0, 10, (224,)).to(device=GPU_TYPE)
            f(x, y, z)

    def _test_cat_max_autotune_impl(self, using_triton_mm):
        def f(x, y):
            y = torch.cos(y)
            x = torch.mm(x, x)
            return torch.cat([x, y])

        f_c = torch.compile(mode="max-autotune-no-cudagraphs")(f)
        inps = [
            torch.randn(32, 32, device=GPU_TYPE),
            torch.randn(32, 32, device=GPU_TYPE),
        ]
        _, code = run_and_get_code(f_c, inps[0], inps[1])
        self.assertEqual(f_c(*inps), f(*inps), atol=0.03, rtol=0.25)

        # mm kernel, and cos kernel
        count = 2 if (using_triton_mm or config.triton.native_matmul) else 1
        FileCheck().check(get_func_call()).check_count(
            get_kernel_launch(), count, exactly=True
        ).run(code[0])

        def f(x, y):
            y = torch.cos(y)
            x = torch.mm(x, x)
            out = torch.cat([x, y])
            return out, x + 1

        f_c = torch.compile(mode="max-autotune-no-cudagraphs")(f)
        _, code = run_and_get_code(f_c, inps[0], inps[1])
        self.assertEqual(f_c(*inps), f(*inps), atol=0.03, rtol=0.25)
        # x has multi-consumers (cat + add), so cat skips pointwise_cat
        # and uses ConcatKernel.  cos is no longer fused into cat, giving
        # one extra kernel launch compared to the single-consumer case.
        count = 3 if (using_triton_mm or config.triton.native_matmul) else 2
        FileCheck().check(get_func_call()).check_count(
            get_kernel_launch(), count, exactly=True
        ).run(code[0])

        def f(x, y):
            y = torch.cos(y)
            x = torch.mm(x, x)
            return torch.cat([x, y]), torch.cat([y, x])

        f_c = torch.compile(mode="max-autotune-no-cudagraphs")(f)
        self.assertEqual(f_c(*inps), f(*inps), atol=0.03, rtol=0.25)

    @config.patch("trace.enabled", True)
    @config.patch({"test_configs.force_extern_kernel_in_multi_template": True})
    @config.patch("triton.native_matmul", False)
    def test_mutation_rename(self):
        torch._logging.set_logs(ir_post_fusion=True)

        def f(x, y, z, other):
            mul = x * y
            diag = torch.diagonal(mul)
            diag.copy_(other)
            x = torch.mm(mul, z)
            y = torch.diagonal(x).add_(torch.tensor(1, device=GPU_TYPE))
            return y

        t = functools.partial(torch.randn, device=GPU_TYPE)
        inps = (t(3, 3), t(3, 3), t(3, 3), t(3))
        fn = torch.compile(f, mode="max-autotune-no-cudagraphs")

        (
            (
                pre_fusion_tream,
                post_fusion_stream,
            ),
            ctx,
        ) = multiple_logs_to_string(
            "torch._inductor.debug", "ir_pre_fusion", "ir_post_fusion"
        )

        with config.patch({"trace.debug_dir": tempfile.mkdtemp()}):
            with (
                self.assertLogs(
                    logging.getLogger("torch._inductor.debug"), level=logging.INFO
                ) as cm,
                ctx(),
            ):
                out = fn(*inps)

        self.assertEqual(f(*inps), out)

        pre_fusion_stream = cm.output[0]
        post_fusion_stream = cm.output[1]

        # before and after finalizing multi template buffer, deps should have the same normalization
        # wrt writes
        FileCheck().check("MultiTemplateBuffer").check("unmet").check_same("buf1").run(
            pre_fusion_stream
        )
        FileCheck().check("ExternKernelSchedulerNode").check("unmet").check_same(
            "buf1"
        ).run(post_fusion_stream)

        torch._logging.set_logs()

    @config.patch({"test_configs.force_extern_kernel_in_multi_template": True})
    def test_cat_max_autotune_extern(self):
        self._test_cat_max_autotune_impl(using_triton_mm=False)

    @config.patch(
        {
            "max_autotune_gemm_backends": "TRITON",
            "benchmark_template_fusion": False,
        }
    )
    def test_cat_max_autotune_triton(self):
        self._test_cat_max_autotune_impl(using_triton_mm=True)

    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_conv_cat(self, search_space):
        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    3, 64, kernel_size=3, stride=1, padding=1, bias=False
                )

            def forward(self, x):
                x = self.conv(x)
                return torch.cat((x, x + 1))

        with config.patch({"max_autotune_gemm_search_space": search_space}):
            with torch.no_grad():
                m = ToyModel().to(device=GPU_TYPE)
                input_tensor = torch.randn(32, 3, 64, 64).to(device=GPU_TYPE)

                # convolution is not currently plannable
                m = torch.compile(m, mode="max-autotune-no-cudagraphs")
                out, code = run_and_get_code(m, input_tensor)
                self.assertEqual(out, m(input_tensor))

                if not TEST_WITH_ROCM:
                    FileCheck().check("def triton_poi_fused_add_cat_").run(code[0])

    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_conv3d(self, search_space):
        fn = torch.nn.functional.conv3d
        image = torch.randn([1, 3, 8, 16, 32])
        filt = torch.randn([3, 3, 7, 7, 7])

        with config.patch(
            {"max_autotune": True, "max_autotune_gemm_search_space": search_space}
        ):
            expected = fn(image, filt)
            actual = torch.compile(fn)(image, filt)
            torch.testing.assert_close(actual, expected, atol=6e-5, rtol=0.001)

    @config.patch(
        max_autotune=True, max_autotune_conv_backends="", layout_optimization=False
    )
    def test_conv_backend(self):
        m = torch.nn.Sequential(
            torch.nn.Conv2d(3, 3, 1, 1),
        ).to(GPU_TYPE)
        inp = torch.randn([2, 3, 16, 16]).to(GPU_TYPE)

        with self.assertRaises(BackendCompilerFailed) as context:
            torch.compile(m)(inp)

        self.assertIn("NoValidChoicesError", str(context.exception))

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @skipIfRocm
    @parametrize("precision", ("tf32", "ieee"))
    @config.patch(max_autotune=True, max_autotune_conv_backends="TRITON")
    @recover_orig_fp32_precision
    def test_conv_template_follows_cudnn_conv_precision(self, precision):
        torch.backends.cudnn.conv.fp32_precision = precision
        x = torch.randn(2, 32, 16, 16, device=GPU_TYPE)
        w = torch.randn(32, 32, 3, 3, device=GPU_TYPE)
        _, code = run_and_get_code(torch.compile(torch.nn.functional.conv2d), x, w)
        expected = precision == "tf32" and torch.cuda.is_tf32_supported()
        self.assertIn(f"ALLOW_TF32 : tl.constexpr = {expected}", code[0])

    def _compile_mm_counting(self, fn, b, mark):
        # Unlike run_and_get_code, this keeps Dynamo's cache across calls so
        # recompiles show up in frame_count.
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=cnt)

        def run(m):
            a = torch.randn(
                *b.shape[:-2], m, b.shape[-2], device=GPU_TYPE, dtype=b.dtype
            )
            mark(a, a.dim() - 2)
            codes = []
            with mock.patch.object(GraphLowering, "save_output_code", codes.append):
                out = compiled(a, b)
            ref = fn(a.double(), b.double())
            err = ((out.double() - ref).abs().max() / ref.abs().max()).item()
            return err, codes

        return cnt, run

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @parametrize("op", ("mm", "bmm"))
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
        }
    )
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m(self, op):
        # A backed dynamic M follows its hint through the TF32 size gate and is
        # guarded, so only crossing M >= 16 recompiles.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        fn = torch.mm if op == "mm" else torch.bmm
        b = torch.randn(*(() if op == "mm" else (2,)), 512, 512, device=GPU_TYPE)
        cnt, run = self._compile_mm_counting(fn, b, torch._dynamo.mark_dynamic)

        err, codes = run(1024)
        self.assertIn("ALLOW_TF32 : tl.constexpr = True", codes[0])
        self.assertLess(err, 1e-2)
        for m in (512, 2048):
            err, codes = run(m)
            self.assertEqual(codes, [])
            self.assertLess(err, 1e-2)
        self.assertEqual(cnt.frame_count, 1)

        err, codes = run(8)
        self.assertEqual(cnt.frame_count, 2)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
        self.assertLessEqual(err, 1e-5)
        for m in (4, 1024):
            run(m)
        self.assertEqual(cnt.frame_count, 2)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
        }
    )
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m_ieee_no_guard(self):
        # With TF32 off the size gate is skipped, so it adds no guard.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        b = torch.randn(512, 512, device=GPU_TYPE)
        cnt, run = self._compile_mm_counting(torch.mm, b, torch._dynamo.mark_dynamic)
        err, codes = run(1024)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
        self.assertLessEqual(err, 1e-5)
        err, codes = run(8)
        self.assertEqual(codes, [])
        self.assertLessEqual(err, 1e-5)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @parametrize("op", ("mm", "bmm"))
    @config.patch({"test_configs.max_mm_configs": 1, "fx_graph_cache": False})
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m_bf16_no_guard(self, op):
        # ALLOW_TF32 only affects fp32 dots, so bf16 adds no guard even with TF32 on.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        fn = torch.mm if op == "mm" else torch.bmm
        b = torch.randn(
            *(() if op == "mm" else (2,)),
            512,
            512,
            device=GPU_TYPE,
            dtype=torch.bfloat16,
        )
        with config.patch(max_autotune=True):
            cnt, run = self._compile_mm_counting(fn, b, torch._dynamo.mark_dynamic)
            for m in (1024, 8, 2048):
                run(m)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @parametrize("sm10x", (False, True))
    @parametrize(
        "n,expected_default,expected_sm10x",
        ((32, False, False), (128, False, True), (512, True, True)),
    )
    @config.patch({"max_autotune": True, "bmm_shared_a": True, "fx_graph_cache": False})
    @recover_orig_fp32_precision
    def test_bmm_shared_a_allow_tf32_uses_gate(
        self, sm10x, n, expected_default, expected_sm10x
    ):
        # The shared-A template goes through the same TF32 gate as the other
        # GEMM templates instead of the raw backend flag.
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        offered = []
        maybe_append_choice = TritonTemplate.maybe_append_choice

        def record(template, choices, **kwargs):
            if template.name == "bmm_shared_a":
                offered.append(kwargs["ALLOW_TF32"])
            return maybe_append_choice(template, choices, **kwargs)

        a = torch.randn(1, 1024, n, device=GPU_TYPE)
        b = torch.randn(64, n, n, device=GPU_TYPE)
        heuristics = "torch._inductor.heuristics.template.triton"
        with (
            mock.patch.object(TritonTemplate, "maybe_append_choice", record),
            mock.patch(
                f"{heuristics}._cuda_tf32_major", return_value=10 if sm10x else 9
            ),
        ):
            torch._dynamo.reset()
            torch.compile(lambda a, b: torch.bmm(a.expand(64, -1, -1), b))(a, b)
        self.assertTrue(offered)
        self.assertEqual(set(offered), {expected_sm10x if sm10x else expected_default})

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
        }
    )
    @recover_orig_fp32_precision
    def test_bmm_allow_tf32_dynamic_n_bounded_range(self):
        # On SM10x a bounded N range spanning a threshold takes the proof path:
        # no TF32, no ConstraintViolationError, no recompile.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled = torch.compile(torch.bmm, backend=cnt)
        a = torch.randn(4, 1024, 512, device=GPU_TYPE)
        heuristics = "torch._inductor.heuristics.template.triton"
        codes = []
        with (
            mock.patch(f"{heuristics}._cuda_tf32_major", return_value=10),
            mock.patch.object(GraphLowering, "save_output_code", codes.append),
        ):
            for n in (128, 96, 400):
                b = torch.randn(4, 512, n, device=GPU_TYPE)
                torch._dynamo.mark_dynamic(b, 2, min=17, max=500)
                out = compiled(a, b)
                self.assertEqual(out, torch.bmm(a, b), atol=1e-1, rtol=1e-2)
        self.assertEqual(cnt.frame_count, 1)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
        }
    )
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m_bounded_range(self):
        # A guard would narrow the user's [2, 4096] range, so the gate needs a
        # proof: no TF32, no ConstraintViolationError, no recompile.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        b = torch.randn(512, 512, device=GPU_TYPE)

        def mark(t, dim):
            torch._dynamo.mark_dynamic(t, dim, min=2, max=4096)

        cnt, run = self._compile_mm_counting(torch.mm, b, mark)
        err, codes = run(1024)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
        self.assertLessEqual(err, 1e-5)
        for m in (8, 2048):
            run(m)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @parametrize("min_m", (2, 4))
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
            # Otherwise the 32-bit indexing guard narrows the min-only range
            # first and raises ConstraintViolationError on main too.
            "avoid_32bit_indexing_guards": True,
        }
    )
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m_min_only(self, min_m):
        # A min-only range [min_m, inf) has no finite upper bound, but a guard
        # would still narrow the user's min, so the gate needs a proof here too.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        b = torch.randn(512, 512, device=GPU_TYPE)

        def mark(t, dim):
            torch._dynamo.mark_dynamic(t, dim, min=min_m)

        cnt, run = self._compile_mm_counting(torch.mm, b, mark)
        err, codes = run(1024)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
        self.assertLessEqual(err, 1e-5)
        for m in (8, 2048):
            run(m)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @parametrize("user_range", ((2, 4096), (2, None)))
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": True,
            "avoid_32bit_indexing_guards": True,
        }
    )
    @torch._functorch.config.patch(enable_autograd_cache=True)
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_user_range_skips_guarded_cache_entry(self, user_range):
        # A plain mark_dynamic compile caches TF32 with an `M >= 16` guard. A
        # later compile with a user min/max must not reuse it: replaying that
        # guard would narrow the user's range and raise ConstraintViolationError.
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        b = torch.randn(512, 512, device=GPU_TYPE)
        lo, hi = user_range

        def mark(t, dim):
            torch._dynamo.mark_dynamic(t, dim, min=lo, max=hi)

        with fresh_cache():
            torch._dynamo.reset()
            _, run = self._compile_mm_counting(torch.mm, b, torch._dynamo.mark_dynamic)
            _, codes = run(1024)
            self.assertIn("ALLOW_TF32 : tl.constexpr = True", codes[0])

            torch._dynamo.reset()
            counters.clear()
            cnt, run = self._compile_mm_counting(torch.mm, b, mark)
            err, codes = run(1024)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
            self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
            self.assertLessEqual(err, 1e-5)
            run(8)
            self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(
        HAS_CUDA_AND_TRITON and torch.cuda.is_tf32_supported(), "requires TF32"
    )
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @config.patch({"max_autotune": False, "fx_graph_cache": False})
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_dynamic_m_default_mode_no_guard(self):
        # Without max-autotune no GEMM template runs, so the gate adds no guard.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        b = torch.randn(2, 512, 512, device=GPU_TYPE)
        cnt, run = self._compile_mm_counting(torch.bmm, b, torch._dynamo.mark_dynamic)
        for m in (1024, 8, 2048):
            run(m)
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @skipIfRocm
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "test_configs.max_mm_configs": 1,
            "fx_graph_cache": False,
        }
    )
    @recover_orig_fp32_precision
    def test_mm_allow_tf32_unbacked_m(self):
        # An unbacked M can't be guarded, so the gate falls back to no TF32.
        torch._dynamo.reset()
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        b = torch.randn(512, 512, device=GPU_TYPE)
        mark = torch._dynamo.decorators.mark_unbacked
        _, run = self._compile_mm_counting(torch.mm, b, mark)
        err, codes = run(1024)
        self.assertIn("ALLOW_TF32 : tl.constexpr = False", codes[0])
        self.assertLessEqual(err, 1e-5)

    def test_non_contiguous_input_mm(self):
        """
        Make sure the triton template can work with non-contiguous inputs without crash.
        Check https://github.com/pytorch/pytorch/issues/125437 for more details.
        """
        x = rand_strided(
            (50257, 2048), (1, 50304), dtype=torch.bfloat16, device=GPU_TYPE
        )
        y = rand_strided((2048, 768), (768, 1), dtype=torch.bfloat16, device=GPU_TYPE)

        @torch.compile(mode="max-autotune")
        def f(x, y):
            return x @ y

        ref = x @ y
        act = f(x, y)
        torch.testing.assert_close(act, ref, atol=2e-2, rtol=1e-2)

    def test_non_contiguous_input_addmm(self):
        b = torch.randn((768), dtype=torch.bfloat16, device=GPU_TYPE)
        x = rand_strided(
            (50257, 2048), (1, 50304), dtype=torch.bfloat16, device=GPU_TYPE
        )
        y = rand_strided((2048, 768), (768, 1), dtype=torch.bfloat16, device=GPU_TYPE)

        @torch.compile(mode="max-autotune")
        def f(x, y):
            return torch.addmm(b, x, y)

        ref = torch.addmm(b, x, y)
        act = f(x, y)
        torch.testing.assert_close(act, ref, atol=2e-2, rtol=1e-2)

    def test_non_contiguous_input_bmm(self):
        x = rand_strided(
            (1, 50257, 2048), (0, 1, 50304), dtype=torch.bfloat16, device=GPU_TYPE
        )
        y = rand_strided(
            (1, 2048, 768), (0, 768, 1), dtype=torch.bfloat16, device=GPU_TYPE
        )

        @torch.compile(mode="max-autotune")
        def f(x, y):
            return torch.bmm(x, y)

        ref = torch.bmm(x, y)
        act = f(x, y)
        torch.testing.assert_close(act, ref, atol=2e-2, rtol=1e-2)

    @unittest.skipIf(
        config.triton.native_matmul,
        "native matmul and Triton template both have accuracy fail (2.2%)",
    )
    def test_non_contiguous_input_mm_plus_mm(self):
        x1 = rand_strided((50257, 2048), (1, 50304), device=GPU_TYPE)
        y1 = rand_strided((2048, 768), (768, 1), device=GPU_TYPE)

        x2 = rand_strided((50257, 2048), (1, 50304), device=GPU_TYPE)
        y2 = rand_strided((2048, 768), (768, 1), device=GPU_TYPE)

        @torch.compile(mode="max-autotune")
        def f(x1, y1, x2, y2):
            return x1 @ y1 + x2 @ y2

        ref = x1 @ y1 + x2 @ y2
        act = f(x1, y1, x2, y2)
        torch.testing.assert_close(act, ref, atol=1e-1, rtol=1e-2)

    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="",
    )
    @unittest.skipIf(
        config.triton.native_matmul, "native matmul generates when size >=2"
    )
    def test_no_valid_choices(self):
        a = torch.zeros([2, 2], device=GPU_TYPE)
        b = torch.zeros([2, 2], device=GPU_TYPE)
        with self.assertRaises(BackendCompilerFailed) as context:
            torch.compile(lambda a, b: a.matmul(b))(a, b)
        self.assertIn("NoValidChoicesError", str(context.exception))

    @unittest.skipIf(
        config.triton.native_matmul, "Only test when template is being called"
    )
    @parametrize("multi_template", (True, False))
    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
    )
    def test_inf_timing(self, multi_template):
        lookup = AlgorithmSelectorCache.lookup

        def mock_lookup(self, *args, **kwargs):
            timings = lookup(self, *args, **kwargs)
            return {choice: float("inf") for choice in timings}

        a = torch.zeros([16, 16], device=GPU_TYPE)
        b = torch.zeros([16, 16], device=GPU_TYPE)
        with (
            patch.object(AlgorithmSelectorCache, "lookup", mock_lookup),
            config.patch(benchmark_template_fusion=multi_template),
        ):
            with self.assertRaises(BackendCompilerFailed) as context:
                torch.compile(lambda a, b: a.matmul(b))(a, b)
            self.assertIn("NoValidChoicesError", str(context.exception))

    @config.patch(force_shape_pad=True, max_autotune=True)
    def test_linear_and_cel(self):
        """
        Similate a GPU without enough SMs. Make sure max-autotune still
        works even when the MultiTritonTemplate encapsulates just extern
        kernels.
        """

        def mock_is_big_gpu(*args, **kwargs):
            return False

        B, T, C, V = 32, 1024, 768, 50257

        linear = nn.Linear(C, V).bfloat16().to(device=GPU_TYPE)
        ce = torch.nn.CrossEntropyLoss()

        def f(x, y):
            x.grad = None
            linear.weight.grad = None
            linear.bias.grad = None

            loss = ce(linear(x), y)
            loss.backward()
            return loss

        x = torch.randn(B * T, C, requires_grad=True).to(GPU_TYPE).bfloat16()
        x.retain_grad()
        y = torch.randint(0, V, (B * T,)).to(GPU_TYPE)

        import torch._inductor.utils as inductor_utils

        with unittest.mock.patch.object(inductor_utils, "is_big_gpu", mock_is_big_gpu):
            opt_f = torch.compile(f)

            expect = (f(x, y), x.grad, linear.weight.grad, linear.bias.grad)
            actual = (opt_f(x, y), x.grad, linear.weight.grad, linear.bias.grad)
            if not same(expect, actual, tol=1e-2):
                raise AssertionError(f"ref:\n{expect}\nact:\n{actual}")

    @config.patch(
        force_shape_pad=True,
        max_autotune=True,
        max_autotune_gemm_backends="TRITON,ATEN",
    )
    def test_addmm_layout_conflict_extern_fallback(self):
        """
        Padding K freezes A at its original row stride, which conflicts with the
        layout the template expects, so the scheduler falls back to the fastest
        extern choice. addmm has two extern choices, and only the fastest one
        has a timing.
        """
        M, K, N = 256, 1778, 640
        a = torch.randn(M * 1792, device=GPU_TYPE, dtype=torch.float16).as_strided(
            (M, K), (1792, 1)
        )
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)
        bias = torch.randn(N, device=GPU_TYPE, dtype=torch.float16).as_strided(
            (M, N), (0, 1)
        )

        out = torch.compile(torch.addmm)(bias, a, b)
        torch.testing.assert_close(out, torch.addmm(bias, a, b), atol=5e-2, rtol=1e-2)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "comprehensive_padding": False,
            "shape_padding": False,
            "triton.num_decompose_k_splits": 10,
        }
    )
    @parametrize("in_pool", [True, False])
    def test_max_autotune_decompose_k_compile_failure(self, in_pool):
        from triton.compiler.errors import CompilationError

        from torch._inductor.codegen.subgraph import SubgraphChoiceCaller
        from torch._inductor.compile_worker.subproc_pool import (
            SubprocException,
            SubprocMain,
            SubprocPickler,
        )

        # Build the SubprocException a pool worker sends back when the job
        # raises, by running the worker's job wrapper in process. Skip pickling
        # so the job can be a closure.
        class NoPickle(SubprocPickler):
            def dumps(self, obj):
                return obj

            def loads(self, data):
                return data

        def job():
            raise RuntimeError("injected compile failure")

        info = SubprocMain.do_job(NoPickle(), 0, job)
        # A kernel failing in a pool worker, or in process.
        exc = (
            SubprocException(info.details, "triton_tem_fused_0")
            if in_pool
            else CompilationError(None, None, "injected compile failure")
        )
        a, b = self._make_matrices(
            32, 32768, 32, dtype=torch.float32, device=GPU_TYPE, requires_grad=False
        )
        with mock.patch.object(
            SubgraphChoiceCaller,
            "_compile_for_benchmarking",
            side_effect=exc,
        ) as compile_mock:
            out, code = run_and_get_code(torch.compile(lambda a, b: a @ b), a, b)
        self.assertTrue(compile_mock.called)
        FileCheck().check_not("decompose_k").run(code[0])
        torch.testing.assert_close(out, a @ b, atol=1e-3, rtol=1e-3)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "comprehensive_padding": False,
            "shape_padding": False,
            "triton.num_decompose_k_splits": 10,
        }
    )
    def test_max_autotune_decompose_k_lowering_bug_propagates(self):
        # Only kernel compile failures drop a subgraph choice; a bug in its
        # lowering, or a failure of the compile pool itself, still fails the
        # compile.
        from torch._inductor.codegen.subgraph import SubgraphChoiceCaller
        from torch._inductor.compile_worker.subproc_pool import SubprocException

        a, b = self._make_matrices(
            32, 32768, 32, dtype=torch.float32, device=GPU_TYPE, requires_grad=False
        )
        for exc in (
            KeyError("injected lowering bug"),
            SubprocException("SubprocPool failed to deliver a result for job 0"),
        ):
            with self.subTest(type(exc).__name__):
                torch._dynamo.reset()
                with mock.patch.object(
                    SubgraphChoiceCaller, "_compile_for_benchmarking", side_effect=exc
                ):
                    with self.assertRaisesRegex(
                        Exception, "injected lowering bug|failed to deliver a result"
                    ):
                        torch.compile(lambda a, b: a @ b)(a, b)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @parametrize("dynamic", (True, False))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("sizes", ((32, 32, 32768), (64, 128, 200000), (64, 64, 177147)))
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "comprehensive_padding": False,
            "shape_padding": False,
            "triton.num_decompose_k_splits": 10,
        }
    )
    def test_max_autotune_decompose_k(self, sizes, dtype, dynamic):
        fp16_red_setting = (
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        )
        bf16_red_setting = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        M, N, K = sizes

        atol = 1e-4
        rtol = 1e-4
        # K can be huge huge, this is why the data distribution is set to iid N(0, K ** 0.5),
        # which makes the result of reductions distributed as N(0, 1).
        a, b = self._make_matrices(
            M,
            K,
            N,
            dtype=dtype,
            device=GPU_TYPE,
            requires_grad=True,
        )

        possible_splits = range(2, min(K // M, K // N) + 1)

        divisors = {split for split in possible_splits if K % split == 0}

        def check_divisors(code):
            for kernel in code:
                if "decompose_k" in kernel:
                    divisor_found = False
                    for divisor in divisors:
                        if f"{divisor}_split" in kernel:
                            divisor_found = True
                            break

                    self.assertTrue(
                        divisor_found,
                        lambda msg: f"{msg}\nCould not find a split in {divisors} in {kernel}",
                    )

        compiled_func = torch.compile(lambda a, b: a @ b, dynamic=dynamic)
        # We assume with the large k dim relative to m, n, decompose_k will be most performant
        out, code = run_and_get_code(compiled_func, a, b)

        if dynamic:
            FileCheck().check_not("extern_kernels.bmm_dtype").check_not(
                "decompose_k"
            ).run(code[0])
        else:
            FileCheck().check("extern_kernels.bmm_dtype").check_regex(
                "triton_.*_fused_.*.run"
            ).check("decompose_k").run(code[0])
            check_divisors(code)
            torch.testing.assert_close(out, a @ b, atol=atol, rtol=rtol)

        # Test adding epilogue also equivalent to eager
        compiled_func = torch.compile(lambda a, b: (a @ b).relu(), dynamic=dynamic)
        out, code = run_and_get_code(compiled_func, a, b)
        if dynamic:
            FileCheck().check_not("extern_kernels.bmm_dtype").check_not(
                "decompose_k"
            ).run(code[0])
        else:
            FileCheck().check("extern_kernels.bmm_dtype").check_regex(
                "triton_.*_fused_.*.run"
            ).check("decompose_k").run(code[0])
            check_divisors(code)
            torch.testing.assert_close(
                compiled_func(a, b), (a @ b).relu(), atol=atol, rtol=rtol
            )

        # Test adding reinterpret view before subgraph
        a = a.transpose(0, 1)
        compiled_func = torch.compile(
            lambda a, b: (a.transpose(0, 1) @ b).relu(), dynamic=dynamic
        )
        out, code = run_and_get_code(compiled_func, a, b)

        if dynamic:
            FileCheck().check_not("extern_kernels.bmm_dtype").check_not(
                "decompose_k"
            ).run(code[0])
        else:
            FileCheck().check("extern_kernels.bmm_dtype").check_regex(
                "triton_.*_fused_.*_0.run"
            ).check("decompose_k").run(code[0])
            check_divisors(code)
            torch.testing.assert_close(
                compiled_func(a, b),
                (a.transpose(0, 1) @ b).relu(),
                atol=atol,
                rtol=rtol,
            )

        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
            fp16_red_setting
        )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            bf16_red_setting
        )

    def test_template_module_key_matches_precompile_worker(self):
        from torch._inductor.codecache import PyCodeCache

        a = torch.randn(256, 128, device=GPU_TYPE)
        b = torch.randn(128, 64, device=GPU_TYPE)
        templates: list[TritonTemplateCaller] = []

        def record(choices):
            templates.extend(c for c in choices if isinstance(c, TritonTemplateCaller))
            return choices

        torch._dynamo.reset()
        add_preprocessing_fn(record)
        try:
            with config.patch(
                {"max_autotune": True, "max_autotune_gemm_backends": "TRITON"}
            ):
                torch.compile(lambda x, y: x @ y)(a, b)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        self.assertTrue(templates)
        for choice in templates:
            with open(choice.bmreq.module_path) as f:
                worker_key, _ = PyCodeCache.write(f.read())
            self.assertEqual(choice.bmreq.module_cache_key, worker_key, choice.name)

    def _compile_dynamic_k_mm(
        self,
        ks,
        mn=(32, 64),
        only_decompose_k=False,
        k_multiple=256,
        dynamic_k=True,
        mark_range=None,
        weak_mark=False,
        cache_templates=True,
        unbacked=False,
    ):
        """Run x.t() @ y with x: (K, M), y: (K, N) for each K, K dynamic from the
        first call. K is passed as (K // k_multiple, k_multiple), so K =
        k_multiple * s0. dynamic_k=None keeps the flag's default. weak_mark uses
        maybe_mark_dynamic, whose range is a warn-only constraint. Pass
        cache_templates=False when the calls compile more than one graph.
        Returns the frame count and the autotune choice names."""
        M, N = mn
        names: list[str] = []

        def record(choices):
            names.extend(c.name for c in choices)
            if only_decompose_k:
                return [
                    c for c in choices if c.name.startswith("decompose_k")
                ] or choices
            return choices

        patches = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "test_configs.max_mm_configs": 1,
            "triton.num_decompose_k_splits": 4,
            "triton.decompose_k_threshold": 32,
            # Before #201005 the generated template code cache was not keyed on
            # the index dtype, so a recompile could replay the first graph's code.
            "enable_caching_generated_triton_templates": cache_templates,
        }
        if dynamic_k is not None:
            patches["triton.decompose_k_dynamic_k"] = dynamic_k
        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda x, y: x.reshape(-1, M).t() @ y.reshape(-1, N), backend=cnt
        )
        add_preprocessing_fn(record)
        try:
            with tf32_off(), config.patch(patches):
                for i, k in enumerate(ks):
                    x = torch.randn(k // k_multiple, k_multiple, M, device=GPU_TYPE)
                    y = torch.randn(k // k_multiple, k_multiple, N, device=GPU_TYPE)
                    if i == 0:
                        kw = {}
                        if mark_range is not None:
                            lo, hi = mark_range
                            kw = {
                                key: v
                                for key, v in (("min", lo), ("max", hi))
                                if v is not None
                            }
                        mark = (
                            torch._dynamo.decorators.mark_unbacked
                            if unbacked
                            else torch._dynamo.maybe_mark_dynamic
                            if weak_mark
                            else torch._dynamo.mark_dynamic
                        )
                        mark(x, 0, **kw)
                        mark(y, 0, **kw)
                    out = compiled(x, y)
                    ref = x.reshape(-1, M).t() @ y.reshape(-1, N)
                    torch.testing.assert_close(
                        out, ref, atol=1e-5 * ref.abs().max(), rtol=1e-5
                    )
        finally:
            clear_preprocessing_fns(clear_defaults=False)
        return cnt.frame_count, names

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k(self):
        """A dynamic K = 256 * s0 gets decompose_k next to ATen mm, and one compile
        serves every K, with decompose_k forced to win."""
        frames, names = self._compile_dynamic_k_mm(
            (16384, 20224, 24832, 32768), only_decompose_k=True
        )
        self.assertEqual(frames, 1)
        self.assertTrue(any(n.startswith("decompose_k") for n in names), names)
        self.assertIn("mm", names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_unbacked(self):
        """An unbacked K gets no decompose_k (it would need a guard), and one
        compile serves every K."""
        frames, names = self._compile_dynamic_k_mm((16384, 20224), unbacked=True)
        self.assertEqual(frames, 1)
        self.assertIn("mm", names)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_no_threshold_guard(self):
        """The threshold (32 * 64 = 2048 here) is decided on the first K's hint
        and not guarded, so Ks on either side reuse one graph."""
        frames, _ = self._compile_dynamic_k_mm((16384, 1024, 20224, 1280, 2048, 512))
        self.assertEqual(frames, 1)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_needs_a_dividing_split(self):
        """A dynamic K that no split is known to divide gets no decompose_k and
        no guard, so a K below the threshold (2048) reuses the graph."""
        frames, names = self._compile_dynamic_k_mm((16391, 20011, 1031), k_multiple=1)
        self.assertEqual(frames, 1)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_off_by_default(self):
        """Without decompose_k_dynamic_k, a dynamic K gets no decompose_k and no
        guard."""
        frames, names = self._compile_dynamic_k_mm((16384, 1024), dynamic_k=None)
        self.assertEqual(frames, 1)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_small_k_first(self):
        """A first K below the threshold gets no decompose_k, and a later large K
        reuses that graph: the first K decides, as for other autotune choices."""
        frames, names = self._compile_dynamic_k_mm((1024, 16384))
        self.assertEqual(frames, 1)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_skips_user_range(self):
        """A K with a declared mark_dynamic range is left alone, so the threshold
        guard cannot narrow the range (ConstraintViolationError)."""
        frames, names = self._compile_dynamic_k_mm((16384, 1024), mark_range=(2, 512))
        self.assertEqual(frames, 1)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_ignores_warn_only_range(self):
        """A maybe_mark_dynamic range is warn-only, so it does not block
        decompose_k."""
        frames, names = self._compile_dynamic_k_mm(
            (16384, 1024), mark_range=(2, 4096), weak_mark=True
        )
        self.assertEqual(frames, 1)
        self.assertTrue(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_warm_cache_skips_user_range(self):
        """A cached graph compiled for an unconstrained K must miss on a later
        compile of the same graph with a declared K range, which is in the FX
        graph cache key."""
        counters.clear()
        with config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False}):
            self._compile_dynamic_k_mm((16384,), cache_templates=False)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)
            frames, names = self._compile_dynamic_k_mm(
                (16384, 1024), mark_range=(2, 512), cache_templates=False
            )
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 2)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(frames, 1)
        self.assertFalse(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_shared_k_no_recompile(self):
        """Two MMs share a dynamic K with thresholds 2048 and 16384. A K sweep
        across both thresholds compiles once (a per-mm guard recompiled twice)."""

        def f(x, y, z):
            x = x.reshape(-1, 32).t()
            return x @ y.reshape(-1, 64), x @ z.reshape(-1, 512)

        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(f, backend=cnt)
        with (
            tf32_off(),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "test_configs.max_mm_configs": 1,
                    "triton.decompose_k_threshold": 32,
                    "triton.decompose_k_dynamic_k": True,
                }
            ),
        ):
            for i, s0 in enumerate((128, 32, 4)):  # K = 32768, 8192, 1024
                x = torch.randn(s0, 256, 32, device=GPU_TYPE)
                y = torch.randn(s0, 256, 64, device=GPU_TYPE)
                z = torch.randn(s0, 256, 512, device=GPU_TYPE)
                if i == 0:
                    for t in (x, y, z):
                        torch._dynamo.mark_dynamic(t, 0)
                for out, ref in zip(compiled(x, y, z), f(x, y, z)):
                    torch.testing.assert_close(
                        out, ref, atol=1e-5 * ref.abs().max(), rtol=1e-5
                    )
        self.assertEqual(cnt.frame_count, 1)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    def test_decompose_k_dynamic_k_shared_k_two_mms(self):
        """Two MMs share a dynamic K that clears both thresholds; both get
        decompose_k."""
        mm_choices: list[list[str]] = []

        def record(choices):
            mm_choices.append([c.name for c in choices])
            return choices

        def f(x, y, z):
            x = x.reshape(-1, 32).t()
            return x @ y.reshape(-1, 64), x @ z.reshape(-1, 512)

        torch._dynamo.reset()
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(f, backend=cnt)
        add_preprocessing_fn(record)
        try:
            with (
                tf32_off(),
                config.patch(
                    {
                        "max_autotune": True,
                        "max_autotune_gemm_backends": "ATEN,TRITON",
                        "test_configs.max_mm_configs": 1,
                        "triton.num_decompose_k_splits": 4,
                        "triton.decompose_k_threshold": 32,
                        "triton.decompose_k_dynamic_k": True,
                    }
                ),
            ):
                # K = 256 * s0 = 32768 clears both thresholds (2048 and 16384).
                x = torch.randn(128, 256, 32, device=GPU_TYPE)
                y = torch.randn(128, 256, 64, device=GPU_TYPE)
                z = torch.randn(128, 256, 512, device=GPU_TYPE)
                for t in (x, y, z):
                    torch._dynamo.mark_dynamic(t, 0)
                outs = compiled(x, y, z)
                for out, ref in zip(outs, f(x, y, z)):
                    torch.testing.assert_close(
                        out, ref, atol=1e-5 * ref.abs().max(), rtol=1e-5
                    )
        finally:
            clear_preprocessing_fns(clear_defaults=False)
        self.assertEqual(cnt.frame_count, 1)
        mm_lists = [names for names in mm_choices if "mm" in names]
        self.assertEqual(len(mm_lists), 2, mm_choices)
        for names in mm_lists:
            self.assertTrue(any(n.startswith("decompose_k") for n in names), names)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    def test_decompose_k_shape_keeps_mm_template_when_exhaustive(self, search_space):
        """On a shape where decompose_k applies even at threshold_multiple=2, CUDA
        drops the plain mm template in the default search. EXHAUSTIVE keeps it.
        HIP keeps it in both search spaces."""
        a, b = self._make_matrices(
            M=32,
            K=32768,
            N=64,
            dtype=torch.bfloat16,
            device=GPU_TYPE,
            requires_grad=False,
        )

        names: list[str] = []

        def record(choices):
            names.extend(c.name for c in choices)
            return choices

        torch._dynamo.reset()
        add_preprocessing_fn(record)
        try:
            with config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "max_autotune_gemm_search_space": search_space,
                    # keeps the exhaustive space from dominating test runtime
                    "test_configs.max_mm_configs": 1,
                    "triton.num_decompose_k_splits": 10,
                }
            ):
                torch.compile(lambda x, y: x @ y)(a, b)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

        # the shape must actually be in decompose_k territory, else the test is vacuous
        self.assertTrue(any(n.startswith("decompose_k") for n in names), names)
        plain_mm = [n for n in names if n.startswith("triton_mm")]
        if search_space == "EXHAUSTIVE" or torch.version.hip is not None:
            self.assertTrue(plain_mm, f"mm_template missing: {names}")
        else:
            self.assertFalse(plain_mm, f"mm_template should be skipped: {names}")

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.num_decompose_k_splits": 10,
        }
    )
    def test_max_autotune_decompose_k_dynamic_input(self):
        def f(a, b):
            a_in = torch.stack((a, a), dim=0)
            return (a_in @ b).relu()

        a, b = self._make_matrices(
            M=32,
            K=32768,
            N=64,
            dtype=torch.bfloat16,
            device=GPU_TYPE,
            requires_grad=True,
        )

        torch._dynamo.reset()
        torch._dynamo.maybe_mark_dynamic(a, 0)
        compiled_func = torch.compile(f)

        with (
            mock.patch(
                "torch._inductor.kernel.mm.use_decompose_k_choice"
            ) as decomp_mock,
            mock.patch(
                "torch._inductor.heuristics.template.decompose_k.filter_decompose_k_splits",
                wraps=filter_decompose_k_splits,
            ) as filter_mock,
        ):
            decomp_mock.side_effect = (
                lambda *args, **kwargs: kwargs.get("threshold_multiple", 1) == 1
            )

            out, code = run_and_get_code(compiled_func, a, b)
            FileCheck().check("decompose_k").check_regex(
                r"s[0-9]+ = s[0-9]+"
            ).check_regex(r"2\*s[0-9]+").check("extern_kernels.bmm_dtype").check_regex(
                "triton_.*_fused_.*.run"
            ).check_regex("s[0-9]+ = 32").run(code[0])
            torch.testing.assert_close(
                out,
                f(a, b),
                atol=1e-4,
                rtol=1e-4,
            )
            # Symbolic shapes keep the unfiltered split list.
            self.assertFalse(filter_mock.called)

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.num_decompose_k_splits": 10,
        }
    )
    def test_max_autotune_decompose_k_dynamic_input_bwd(self):
        def f(a, b):
            # 256 * s0
            a_in = torch.cat([a for _ in range(256)], dim=0)
            return (a_in @ b).relu().sum()

        a, b = self._make_matrices(
            M=8,
            K=64,
            N=32768,
            dtype=torch.bfloat16,
            device=GPU_TYPE,
            requires_grad=True,
        )

        torch._dynamo.reset()
        torch._dynamo.maybe_mark_dynamic(a, 0)
        compiled_func = torch.compile(f)
        res = compiled_func(a, b)
        res.backward()

        with mock.patch(
            "torch._inductor.kernel.mm.use_decompose_k_choice"
        ) as decomp_mock:
            decomp_mock.side_effect = (
                lambda *args, **kwargs: kwargs.get("threshold_multiple", 1) == 1
            )

            def fwd_bwd():
                out = compiled_func(a, b)
                out.backward()
                return out

            # The mock only affects autotuning choices, so the backward has
            # to be compiled (not served from the AOTAutograd/FX caches)
            # inside this block for the choice to show up in the code. Both
            # passes are captured together because the backward is only
            # compiled once .backward() runs.
            torch._dynamo.reset()
            with fresh_cache():
                out, code = run_and_get_code(fwd_bwd)

            FileCheck().check("decompose_k").check_regex(
                r"s[0-9]+ = s[0-9]+"
            ).check_regex(r"256\*s[0-9]+").check(
                "extern_kernels.bmm_dtype"
            ).check_regex("triton_.*_fused_.*.run").check_regex("s[0-9]+ = 8").run(
                # code[1] in this case given backwards
                code[1]
            )

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.num_decompose_k_splits": 10,
        }
    )
    def test_max_autotune_decompose_k_output_stride(self):
        def f(a, b):
            a = a.transpose(0, 1)
            return a @ b

        a = torch.randn((32768, 256), device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn((32768, 1152), device=GPU_TYPE, dtype=torch.bfloat16)

        b = b[:, :1096]

        # Force only decomposeK choice
        with (
            override_template_heuristics(
                device_type=GPU_TYPE,
                template_op_pairs=[(torch._inductor.kernel.mm.mm_template.name, "mm")],
            ),
            mock.patch(
                "torch._inductor.kernel.mm.use_decompose_k_choice"
            ) as decompose_mock,
        ):
            decompose_mock.return_value = True
            compiled_f = torch.compile(f)
            out, code = run_and_get_code(compiled_f, a, b)

            # Output stride equal to original gm output stride
            # If output stride is not correctly checked, this will be (1152, 1) which can cause nans
            self.assertEqual(out.stride(), (1096, 1))

            FileCheck().check_not("extern_kernels.bmm_dtype").check(
                "decompose_k"
            ).check(
                f" empty_strided_{GPU_TYPE}((256, 1096), (1096, 1), torch.bfloat16)"
            ).run(code[0])

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @parametrize("sizes", ((64, 128, 256), (128, 256, 512), (256, 512, 1024)))
    @config.patch(
        max_autotune=True,
    )
    def test_max_autotune_contiguous_transform_mm(self, sizes, dtype):
        """
        Test the contiguous subgraph transform with A * transpose(B) pattern.
        This transform makes the second matrix contiguous before the matmul.
        """
        M, N, K = sizes

        def mm_transpose(a, b):
            return a @ b.transpose(0, 1)

        a = torch.randn(M, K, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(N, K, dtype=dtype, device=GPU_TYPE, requires_grad=True)

        # Compute fp64 baseline
        a_fp64 = a.to(torch.float64)
        b_fp64 = b.to(torch.float64)
        expected_fp64 = mm_transpose(a_fp64, b_fp64)

        # Force only contiguous choice to test the transform
        with (
            mock.patch(
                "torch._inductor.heuristics.template.contiguous_mm.use_contiguous"
            ) as contiguous_mock,
        ):
            contiguous_mock.return_value = True

            compiled_func = torch.compile(mm_transpose)
            out, code = run_and_get_code(compiled_func, a, b)

            # Verify correctness against fp64 baseline
            torch.testing.assert_close(
                out, expected_fp64.to(dtype), atol=1e-2, rtol=1e-2
            )

            # Check that contiguous transform was used
            FileCheck().check("contiguous_mm").run(code[0])

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @parametrize("sizes", ((64, 128, 256), (128, 256, 512), (256, 512, 1024)))
    @config.patch(
        max_autotune=True,
    )
    def test_max_autotune_contiguous_transform_addmm(self, sizes, dtype):
        """
        Test the contiguous subgraph transform for addmm with non-contiguous second matrix.
        """
        M, N, K = sizes

        def addmm_transpose(inp, a, b):
            return torch.addmm(inp, a, b.transpose(0, 1))

        inp = torch.randn(M, N, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        a = torch.randn(M, K, dtype=dtype, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(N, K, dtype=dtype, device=GPU_TYPE, requires_grad=True)

        # Compute fp64 baseline
        inp_fp64 = inp.to(torch.float64)
        a_fp64 = a.to(torch.float64)
        b_fp64 = b.to(torch.float64)
        expected_fp64 = addmm_transpose(inp_fp64, a_fp64, b_fp64)

        # Force contiguous choice to test the transform
        with (
            mock.patch(
                "torch._inductor.heuristics.template.contiguous_mm.use_contiguous"
            ) as contiguous_mock,
        ):
            contiguous_mock.return_value = True

            compiled_func = torch.compile(addmm_transpose)
            out, code = run_and_get_code(compiled_func, inp, a, b)

            # Verify correctness against fp64 baseline
            torch.testing.assert_close(
                out, expected_fp64.to(dtype), atol=1e-2, rtol=1e-2
            )

            # Check that contiguous transform was used
            FileCheck().check("contiguous_addmm").run(code[0])

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("beta", (0.0, 0.5))
    @config.patch(max_autotune=True)
    def test_max_autotune_contiguous_transform_addmm_scalars(self, beta):
        def addmm_transpose(inp, a, b):
            return torch.addmm(inp, a, b.transpose(0, 1), beta=beta, alpha=2.0)

        inp = torch.randn(64, 128, device=GPU_TYPE)
        a = torch.randn(64, 256, device=GPU_TYPE)
        b = torch.randn(128, 256, device=GPU_TYPE)
        with mock.patch(
            "torch._inductor.heuristics.template.contiguous_mm.use_contiguous",
            return_value=True,
        ):
            out, code = run_and_get_code(torch.compile(addmm_transpose), inp, a, b)

        # contiguous_addmm calls addmm without alpha and beta.
        FileCheck().check_not("contiguous_addmm").run(code[0])
        self.assertEqual(out, addmm_transpose(inp, a, b), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @parametrize("dynamic", (False, True))
    def test_max_autotune_contiguous_transform_non_contiguous_second_matrix(
        self, dynamic
    ):
        """
        Test that contiguous transform is only applied when the second matrix is non-contiguous.
        """
        M, N, K = 64, 128, 64

        def mm(a, b):
            return a @ b

        a = torch.randn(M, K, dtype=torch.float32, device=GPU_TYPE)
        b_contiguous = torch.randn(K, N, dtype=torch.float32, device=GPU_TYPE)
        b_non_contiguous = torch.randn(
            N, K, dtype=torch.float32, device=GPU_TYPE
        ).transpose(0, 1)

        # Compute fp64 baselines without max_autotune (since fp64 doesn't work with max_autotune=True)
        a_fp64 = a.to(torch.float64)
        b_contiguous_fp64 = b_contiguous.to(torch.float64)
        b_non_contiguous_fp64 = b_non_contiguous.to(torch.float64)

        expected1_fp64 = mm(a_fp64, b_contiguous_fp64)
        expected2_fp64 = mm(a_fp64, b_non_contiguous_fp64)

        with config.patch(
            max_autotune=True,
        ):
            # Test with contiguous second matrix - should not use contiguous transform
            compiled_func_contiguous = torch.compile(mm, dynamic=dynamic)
            out1, code1 = run_and_get_code(compiled_func_contiguous, a, b_contiguous)

            # Should not contain contiguous transform
            try:
                FileCheck().check("contiguous_mm").run(code1[0])
                self.fail(
                    "Contiguous transform should not be used for contiguous matrices"
                )
            except RuntimeError:
                pass  # Expected - contiguous transform should not be used

            # Test with non-contiguous second matrix - should use contiguous transform
            with (
                mock.patch(
                    "torch._inductor.heuristics.template.contiguous_mm.use_contiguous"
                ) as contiguous_mock,
            ):
                contiguous_mock.return_value = True

                compiled_func_non_contiguous = torch.compile(mm, dynamic=dynamic)
                out2, code2 = run_and_get_code(
                    compiled_func_non_contiguous, a, b_non_contiguous
                )

                # Should contain contiguous transform
                FileCheck().check("contiguous_mm").run(code2[0])

        # Verify correctness against fp64 baselines
        torch.testing.assert_close(
            out1, expected1_fp64.to(torch.float32), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            out2, expected2_fp64.to(torch.float32), atol=1e-2, rtol=1e-2
        )

    @unittest.skipIf(not torch.version.hip, "ROCM only")
    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
    )
    def test_max_autotune_contiguous_transform_with_epilogue(self):
        """
        Test contiguous transform with epilogue operations like relu.
        """
        M, N, K = 128, 256, 512

        def mm_transpose_relu(a, b):
            return (a @ b.transpose(0, 1)).relu()

        a = torch.randn(M, K, dtype=torch.float32, device=GPU_TYPE)
        b = torch.randn(N, K, dtype=torch.float32, device=GPU_TYPE)

        # Compute fp64 baseline
        a_fp64 = a.to(torch.float64)
        b_fp64 = b.to(torch.float64)
        expected_fp64 = mm_transpose_relu(a_fp64, b_fp64)

        # Force contiguous transform
        with (
            mock.patch(
                "torch._inductor.heuristics.template.contiguous_mm.use_contiguous"
            ) as contiguous_mock,
        ):
            contiguous_mock.return_value = True

            compiled_func = torch.compile(mm_transpose_relu)
            out, code = run_and_get_code(compiled_func, a, b)

            # Verify correctness against fp64 baseline
            torch.testing.assert_close(
                out, expected_fp64.to(torch.float32), atol=1e-2, rtol=1e-2
            )

            # Check that contiguous transform was used
            FileCheck().check("contiguous_mm").run(code[0])

    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
    )
    def test_override_template_heuristics_with_custom_class(self):
        """
        Test that override_template_heuristics works with a custom heuristic class.
        Verifies that get_template_heuristic returns an instance of our custom class
        and that get_template_configs yields the expected configs.
        """
        from torch._inductor.heuristics.registry import (
            get_registered_heuristic_class,
            get_template_heuristic,
        )
        from torch._inductor.kernel.mm import MMKernelInputs

        template_uid = torch._inductor.kernel.mm.mm_template.uid

        # Get the base heuristic class that would normally be used for mm_template
        base_heuristic_class = get_registered_heuristic_class(
            template_uid, GPU_TYPE, "mm"
        )
        self.assertIsNotNone(base_heuristic_class)

        # Create a dummy graph for the GraphLowering context
        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)

        # The graph handler is needed to create IR nodes and use V.graph.sizevars
        with V.set_graph_handler(graph), config.patch({"max_autotune": True}):
            # Create IR Buffer nodes for testing (not actual tensors)
            mat1 = Buffer(
                name="mat1",
                layout=FixedLayout(
                    torch.device(GPU_TYPE),
                    dtype=torch.float32,
                    size=(64, 64),
                ),
            )
            mat2 = Buffer(
                name="mat2",
                layout=FixedLayout(
                    torch.device(GPU_TYPE),
                    dtype=torch.float32,
                    size=(64, 64),
                ),
            )
            kernel_inputs = MMKernelInputs([mat1, mat2])

            # Get the first config from the original heuristic to use as our expected config
            base_heuristic = base_heuristic_class()
            expected_config = next(
                iter(base_heuristic.get_template_configs(kernel_inputs, "mm"))
            )

            # Create a custom heuristic class that only yields the single expected config
            class CustomMMHeuristic(base_heuristic_class):
                def get_template_configs(self, kernel_inputs, op_name):
                    yield expected_config

            with override_template_heuristics(
                device_type=GPU_TYPE,
                template_op_pairs=[(template_uid, "mm")],
                override_heuristic_class=CustomMMHeuristic,
            ):
                # Get the heuristic and verify it's our custom class
                heuristic = get_template_heuristic(template_uid, GPU_TYPE, "mm")
                self.assertIsInstance(heuristic, CustomMMHeuristic)
                self.assertIsInstance(heuristic, base_heuristic_class)

                # Verify get_template_configs yields only the expected config
                configs = list(heuristic.get_template_configs(kernel_inputs, "mm"))
                self.assertEqual(len(configs), 1)
                self.assertEqual(configs[0], expected_config)

    def test_bmm_out_dtype(self):
        def f(a, b):
            return torch.bmm(a, b, out_dtype=torch.float32)

        a = torch.randn(2, 3, 4, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(2, 4, 5, device=GPU_TYPE, dtype=torch.float16)
        expected = torch.bmm(a.float(), b.float())
        with config.patch(
            max_autotune=False,
            max_autotune_gemm_backends="ATEN",
        ):
            compiled_f = torch.compile(f)
            out, code = run_and_get_code(compiled_f, a, b)
            bmm_call = (
                f"aoti_torch_{GPU_TYPE}_bmm_dtype_out"
                if config.cpp_wrapper
                else "extern_kernels.bmm_dtype"
            )
            FileCheck().check(bmm_call).run(code[0])
            self.assertEqual(out, expected, atol=1e-3, rtol=1e-3)

    def test_triton_bmm_out_dtype(self):
        def f(a, b, out_dtype=torch.float32):
            return torch.bmm(a, b, out_dtype=out_dtype)

        a = torch.randn(2, 3, 4, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(2, 4, 5, device=GPU_TYPE, dtype=torch.float16)
        expected = torch.bmm(a.float(), b.float())
        with config.patch(
            max_autotune=True,
            max_autotune_gemm_backends="TRITON",
        ):
            compiled_f = torch.compile(f)
            out, code = run_and_get_code(compiled_f, a, b, out_dtype=torch.float32)
            FileCheck().check("triton_tem_fused_bmm").run(code[0])
            self.assertEqual(out, expected, atol=1e-3, rtol=1e-3)

    def test_triton_template_generated_code_cache_key(self):
        generate_and_load_args = set(
            inspect.signature(
                torch._inductor.select_algorithm.TritonTemplate.generate_and_load
            ).parameters
        )
        make_key_args = set(
            inspect.signature(
                torch._inductor.select_algorithm.GeneratedCodeCache.make_key
            ).parameters
        )

        # Parameters intentionally excluded from the cache key:
        # - generate_with_caching: controls whether the cache is used at all; it
        #   doesn't affect the generated code.
        # - prefix_inputs_fusion_indices: no producers are fused at autotune time,
        #   so the generated code doesn't depend on it. On a cache hit, def_kernel
        #   is replayed on the new kernel, which rebuilds the store-output allowed
        #   inputs from its own indices, and the scheduling-time render receives
        #   the indices through kernel_options.
        # make_key also takes index_dtype, which generate_and_load derives itself.
        self.assertEqual(
            generate_and_load_args
            - {"generate_with_caching", "prefix_inputs_fusion_indices"}
            | {"index_dtype"},
            make_key_args,
        )
        self.assertEqual(len(generate_and_load_args), 22)

    @fresh_cache()
    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "TRITON",
            # Isolate from batch_linear_lhs (on by default on XPU): the two
            # matmuls share the dynamo tracker for repeated inputs and would
            # otherwise fuse.
            "post_grad_fusion_options": {},
        }
    )
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    def test_triton_template_generated_code_cache_strategy(self):
        def func_test1(x, y, z, m):
            a = torch.matmul(x, y)
            b = torch.matmul(z, m)
            return a, b

        a = torch.rand(10, 22, device=GPU_TYPE)
        b = torch.rand(22, 30, device=GPU_TYPE)
        # Test that the testing strategy works by overriding input_dependent_preserved_state and simulate a cache hit.
        with unittest.mock.patch(
            "torch._inductor.select_algorithm.TritonTemplateKernel.input_dependent_preserved_state",
            new=(lambda self: "same always"),
        ):
            with self.assertRaisesRegex(
                torch._inductor.exc.InductorError,
                r".*Generated code cache results in wrong output.*",
            ):
                torch.compile(func_test1, dynamic=False)(a, b, a, b)

    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "TRITON",
            # Isolate from batch_linear_lhs (on by default on XPU): the two
            # matmuls share the dynamo tracker for repeated inputs and would
            # otherwise fuse.
            "post_grad_fusion_options": {},
        }
    )
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    def test_triton_template_generated_code_caching(self):
        def reset_counters():
            torch._dynamo.utils.counters.clear()

        def hits():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_hit"
            ]

        def misses():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_miss"
            ]

        # remove white space from x.
        def remove_white_space(x: str) -> str:
            return re.sub(r"\s+", "", x)

        def get_cache_key_and_events() -> tuple[str, str]:
            cache = TritonTemplate.all_templates["mm"]._generated_code_cache._cache
            cache_key = next(iter(cache))
            events = str(cache[cache_key].events)
            return cache_key, events

        def func_test1(x, y, z, m):
            a = torch.matmul(x, y)
            b = torch.matmul(z, m)
            return a, b

        a = torch.rand(10, 22, device=GPU_TYPE)
        b = torch.rand(22, 30, device=GPU_TYPE)

        # Valid cache hit.
        with fresh_cache():
            reset_counters()
            compile_results = torch.compile(func_test1, dynamic=False)(a, b, a, b)
            eager_results = func_test1(a, b, a, b)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)
            self.assertEqual(hits(), 4)
            self.assertEqual(misses(), 4)

            cache_key, events = get_cache_key_and_events()

            if not TEST_WITH_ROCM:
                expected = """{
                        'input_nodes':[
                            "[[10,22],[22,1],torch.float32,device(type='cuda',index=0),0]",
                            "[[22,30],[30,1],torch.float32,device(type='cuda',index=0),0]"],
                        'input_aliasing':(0,1),
                        'num_stages':1,'num_warps':2,'prefix_args':0,'suffix_args':0,'call_sizes':[10,30],
                        'layout':"[[10,30],[30,1],torch.float32,device(type='cuda',index=0),0]",
                        'num_consumer_groups':0,'num_buffers_warp_spec':0,'epilogue_fn_hash':'identity','tma_store':False,
                        'tma_load_for_template_epilogue':False,'transpose_discontiguous_tensor_descriptors_override':None,
                        'kwargs':{'EVEN_K':False,'USE_FAST_ACCUM':False,'ACC_TYPE':'tl.float32',
                        'BLOCK_M':16,'BLOCK_N':32,'BLOCK_K':16,'GROUP_M':8,'ALLOW_TF32':False},
                        'index_dtype':'tl.int32','hint_override':None,'emulate_precision_casts':False,
                        'triton_meta':None}"""

                expected = expected.replace("cuda", GPU_TYPE)
                self.assertExpectedInline(
                    remove_white_space(cache_key),
                    remove_white_space(expected),
                )

                self.assertEqual(
                    remove_white_space(events),
                    remove_white_space("""[('def_kernel', ['A', 'B'], {})]"""),
                )

        # Test symbolic shapes with different symbols. Will cache miss due to different symbols in inputs.
        with fresh_cache():
            a = torch.rand(10, 22, device=GPU_TYPE)
            b = torch.rand(22, 30, device=GPU_TYPE)

            c = torch.rand(9, 21, device=GPU_TYPE)
            d = torch.rand(21, 30, device=GPU_TYPE)
            reset_counters()
            compiled_results = torch.compile(func_test1, dynamic=True)(a, b, c, d)
            eager_results = func_test1(a, b, c, d)

            self.assertEqual(compiled_results, eager_results, atol=0.05, rtol=0.05)

            self.assertEqual(hits(), 0)
            self.assertEqual(misses(), 8)

            cache_key, events = get_cache_key_and_events()

            if not TEST_WITH_ROCM:
                expected = """{
                    'input_nodes':[
                        "[[s77,s27],[s27,1],torch.float32,device(type='cuda',index=0),0]",
                        "[[s27,s94],[s94,1],torch.float32,device(type='cuda',index=0),0]"],
                    'input_aliasing':(0,1),
                    'num_stages':1,'num_warps':2,'prefix_args':0,'suffix_args':0,'call_sizes':[s77,s94],
                    'layout':"[[s77,s94],[s94,1],torch.float32,device(type='cuda',index=0),0]",'num_consumer_groups':0,
                    'num_buffers_warp_spec':0,'epilogue_fn_hash':'identity','tma_store':False,
                    'tma_load_for_template_epilogue':False,'transpose_discontiguous_tensor_descriptors_override':None,
                    'kwargs':{'EVEN_K':False,'USE_FAST_ACCUM':False,'ACC_TYPE':'tl.float32','BLOCK_M':16,'BLOCK_N':32,
                    'BLOCK_K':16,'GROUP_M':8,'ALLOW_TF32':False},
                    'index_dtype':'tl.int32','hint_override':None,'emulate_precision_casts':False,
                    'triton_meta':None}"""
                expected = expected.replace("cuda", GPU_TYPE)
                self.assertExpectedInline(
                    remove_white_space(cache_key),
                    remove_white_space(expected),
                )

                self.assertExpectedInline(
                    remove_white_space(events),
                    remove_white_space(
                        """[('def_kernel',['A','B'],{}),('size',['A',0],{}),('size',['B',1],{}),('size',['A',1],{})]"""
                    ),
                )
                self.assertExpectedInline(
                    remove_white_space(events),
                    remove_white_space(
                        """[
                            ('def_kernel', ['A', 'B'], {}),
                            ('size', ['A', 0], {}),
                            ('size', ['B', 1], {}),
                            ('size', ['A', 1], {})]
                        """
                    ),
                )

        # Test duck typing.
        with fresh_cache():
            reset_counters()

            compile_results = torch.compile(func_test1, dynamic=True)(a, b, a, b)
            eager_results = func_test1(a, b, a, b)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)

            self.assertEqual(hits(), 4)
            self.assertEqual(misses(), 4)

        # Test loop.
        def test_func2(x):
            for _ in range(10):
                x = torch.matmul(x, x)
            return x

        with fresh_cache():
            reset_counters()
            input = torch.rand(10, 10, device=GPU_TYPE)

            compile_results = torch.compile(test_func2, dynamic=False)(input)
            eager_results = test_func2(input)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)

            self.assertEqual(hits(), 36)
            self.assertEqual(misses(), 4)

        with fresh_cache():
            reset_counters()
            input = torch.rand(10, 10, device=GPU_TYPE)

            compile_results = torch.compile(test_func2, dynamic=True)(input)
            eager_results = test_func2(input)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)

            self.assertEqual(hits(), 36)
            self.assertEqual(misses(), 4)

        # No cache hit due to symbolic expressions passed i.e mm(s0 + s1, 2) vs mm(s3, 2).
        reset_counters()

        def test_func3(x, y, z, m, l):
            a = torch.matmul(x, y)
            b = torch.matmul(torch.cat([x, z], 1), torch.cat([y, m, l], 0))
            return a, b

        with fresh_cache():
            a = torch.rand(10, 22, device=GPU_TYPE)
            b = torch.rand(22, 30, device=GPU_TYPE)
            c = torch.rand(10, 11, device=GPU_TYPE)
            d = torch.rand(8, 30, device=GPU_TYPE)
            e = torch.rand(3, 30, device=GPU_TYPE)

            compile_results = torch.compile(test_func3, dynamic=True)(a, b, c, d, e)
            eager_results = test_func3(a, b, c, d, e)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)

            self.assertEqual(hits(), 0)
            self.assertEqual(misses(), 7)

    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    def test_triton_template_generated_code_caching_bmm(self):
        def func_test1(x, y, z, m):
            a = torch.bmm(x, y)
            b = torch.bmm(z, m)
            return a, b

        a = torch.rand(10, 10, 22, device=GPU_TYPE)
        b = torch.rand(10, 22, 30, device=GPU_TYPE)

        def hits():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_hit"
            ]

        def misses():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_miss"
            ]

        # Valid cache hit.
        with fresh_cache():
            torch._dynamo.utils.counters.clear()
            compile_results = torch.compile(func_test1, dynamic=False)(a, b, a, b)
            eager_results = func_test1(a, b, a, b)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)
            self.assertEqual(hits(), 4)
            self.assertEqual(misses(), 4)

    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "ATEN, TRITON",
            # Isolate from batch_linear_lhs (on by default on XPU); every mm
            # here feeds an add, so this patch is belt-and-suspenders.
            "post_grad_fusion_options": {},
        }
    )
    @unittest.skipIf(config.triton.native_matmul, "only test on template-based matmul")
    def test_triton_template_generated_code_caching_mm_plus_mm(self):
        def func_test1(x, y, z, m):
            a = torch.mm(x, y)
            b = torch.mm(z, m)
            sum1 = a + b

            c = torch.mm(x, y)
            d = torch.mm(z, m)
            sum2 = c + d
            return sum1, sum2

        a = torch.rand(10, 40, device=GPU_TYPE)
        b = torch.rand(40, 30, device=GPU_TYPE)

        def hits():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_hit"
            ]

        def misses():
            return torch._dynamo.utils.counters["inductor"][
                "generated_module_cache_miss"
            ]

        # Valid cache hit.
        with fresh_cache():
            torch._dynamo.utils.counters.clear()
            compile_results = torch.compile(func_test1, dynamic=False)(a, b, a, b)
            eager_results = func_test1(a, b, a, b)
            self.assertEqual(compile_results, eager_results, atol=0.05, rtol=0.05)
            self.assertEqual(hits(), 4)
            self.assertEqual(misses(), 4)

    def test_generated_code_cache_key_input_aliasing(self):
        """make_key must distinguish aliased inputs, e.g. mm(x, x), from
        distinct inputs with identical layouts, and stay name-insensitive."""

        def make_layout():
            return FixedLayout(torch.device("cpu"), torch.float32, [8, 8], [8, 1])

        a = Buffer(name="buf_a", layout=make_layout())
        b = Buffer(name="buf_b", layout=make_layout())

        def key(*input_nodes):
            return GeneratedCodeCache().make_key(
                input_nodes=input_nodes,
                num_stages=1,
                num_warps=4,
                call_sizes=[8, 8],
                prefix_args=0,
                suffix_args=0,
                epilogue_fn=identity,
                epilogue_fn_hash=None,
                tma_store=False,
                tma_load_for_template_epilogue=False,
                transpose_discontiguous_tensor_descriptors_override=None,
                subgraphs=None,
                workspace_args=(),
                layout=make_layout(),
                num_consumer_groups=0,
                num_buffers_warp_spec=0,
                kwargs={},
                index_dtype="tl.int32",
            )

        # Identical layouts but different aliasing must not collide.
        self.assertNotEqual(key(a, a), key(a, b))
        # The aliasing pattern is insensitive to buffer names.
        self.assertEqual(key(a, a), key(b, b))
        self.assertEqual(key(a, b), key(b, a))
        self.assertIn("'input_aliasing': (0, 1)", key(a, b))

    def test_triton_benchmark_request_multiple_workspaces(self):
        """TritonBenchmarkRequest must materialize multiple workspace placeholders
        in order, zero-filling only those marked zero_fill=True."""
        from types import SimpleNamespace

        from torch._inductor.autotune_process import (
            TensorMeta,
            TritonCPUBenchmarkRequest,
        )
        from torch._inductor.select_algorithm import WORKSPACE_ARG_PLACEHOLDER

        captured_args: list[object] = []

        class FakeKernel:
            with_bandwidth_info = True

            def run(self, *args, **kwargs):
                captured_args.extend(args)

        fake_mod = SimpleNamespace(fake_kernel=FakeKernel())
        out = torch.empty((4, 4), dtype=torch.float32, device="cpu")
        meta = TensorMeta(
            device=out.device,
            dtype=out.dtype,
            sizes=out.shape,
            strides=out.stride(),
            offset=0,
        )

        # Pre-fill allocated workspaces with a non-zero sentinel so the zero_fill
        # assertions cannot pass by accident on freshly zeroed OS pages.
        def dirty_empty(shape, *, dtype=None, device=None, **kwargs):
            return torch.full(shape, 0x5A, dtype=dtype, device=device)

        # Multi-workspace path: one zero-filled, one uninitialized.
        bmreq = TritonCPUBenchmarkRequest(
            kernel_name="fake_kernel",
            input_tensor_meta=[meta],
            output_tensor_meta=meta,
            extra_args=[
                4,
                WORKSPACE_ARG_PLACEHOLDER,
                WORKSPACE_ARG_PLACEHOLDER,
                1,
                1,
                1,
            ],
            module_path="fake.py",
            module_cache_key="fake_key",
            num_stages=1,
            num_warps=4,
            workspace_specs=((64, True), (256, False)),
        )
        with (
            patch(
                "torch._inductor.autotune_process.PyCodeCache.load_by_key_path",
                return_value=fake_mod,
            ),
            patch(
                "torch._inductor.autotune_process.torch.empty", side_effect=dirty_empty
            ),
        ):
            run_fn = bmreq.make_run_fn(out, out=out)
            run_fn()

        # captured_args: (in0, out, 4, ws0, ws1, 1, 1, 1)
        ws0, ws1 = captured_args[3], captured_args[4]
        self.assertIsInstance(ws0, torch.Tensor)
        self.assertIsInstance(ws1, torch.Tensor)
        self.assertEqual(ws0.shape, (64,))
        self.assertEqual(ws0.dtype, torch.uint8)
        self.assertTrue(torch.all(ws0 == 0))
        self.assertEqual(ws1.shape, (256,))
        self.assertEqual(ws1.dtype, torch.uint8)
        self.assertTrue(torch.all(ws1 == 0x5A))

        # Single zero-filled workspace.
        captured_args.clear()
        single_bmreq = TritonCPUBenchmarkRequest(
            kernel_name="fake_kernel",
            input_tensor_meta=[meta],
            output_tensor_meta=meta,
            extra_args=[WORKSPACE_ARG_PLACEHOLDER, 1, 1, 1],
            module_path="fake.py",
            module_cache_key="fake_key",
            num_stages=1,
            num_warps=4,
            workspace_specs=((32, True),),
        )
        with (
            patch(
                "torch._inductor.autotune_process.PyCodeCache.load_by_key_path",
                return_value=fake_mod,
            ),
            patch(
                "torch._inductor.autotune_process.torch.empty", side_effect=dirty_empty
            ),
        ):
            single_bmreq.make_run_fn(out, out=out)()

        self.assertEqual(captured_args[2].shape, (32,))
        self.assertTrue(torch.all(captured_args[2] == 0))

    def test_xpu_split_k_kwargs_separates_counters_and_partials(self):
        """Split-K must keep fixed 1 KiB ZERO_PER_GRAPH counters separate from
        UNINITIALIZED fp32 partials, and cache keys must bypass on workspace tuples."""
        import itertools
        from types import SimpleNamespace

        import sympy

        from torch._inductor.codegen.common import WorkspaceZeroMode
        from torch._inductor.heuristics.template.triton import (
            XPUNonPersistentMMTemplateConfigHeuristic,
        )
        from torch._inductor.virtualized import V

        heuristic = XPUNonPersistentMMTemplateConfigHeuristic()
        dev = torch.device("xpu:0")
        m_sym = sympy.Symbol("u0", integer=True, positive=True)
        fake_inputs = SimpleNamespace(
            mnk_symbolic=lambda: (m_sym, sympy.Integer(256), sympy.Integer(1024)),
            device=lambda: dev,
        )
        fake_graph = SimpleNamespace(workspace_id=itertools.count())
        with V.set_graph_handler(fake_graph):
            kw = heuristic._split_k_kwargs(
                fake_inputs,
                {"SPLIT_K": 4, "BLOCK_M": 64, "BLOCK_N": 64},
            )

        self.assertNotIn("workspace_arg", kw)
        self.assertNotIn("SPLIT_K_MAX_TILES", kw)
        ws_args = kw["workspace_args"]
        self.assertEqual(len(ws_args), 2)
        counters, partials = ws_args

        self.assertEqual(counters.count, sympy.Integer(heuristic.SPLIT_K_MAX_TILES))
        self.assertEqual(counters.zero_mode, WorkspaceZeroMode.ZERO_PER_GRAPH)
        self.assertEqual(counters.dtype, torch.int32)
        self.assertEqual(counters.inner_name, "ws_ptr")
        self.assertEqual(counters.outer_name, WorkspaceArg.shared_name("splitk", dev))

        self.assertEqual(partials.zero_mode, WorkspaceZeroMode.UNINITIALIZED)
        self.assertEqual(partials.dtype, torch.float32)
        self.assertEqual(partials.inner_name, "partials_ptr")
        self.assertIn(m_sym, partials.count.free_symbols)

        # GeneratedCodeCache.make_key must refuse to cache when workspace_args
        # is non-empty, and stay cacheable when workspace_args is empty ().
        layout = FixedLayout(torch.device("cpu"), torch.float32, [8, 8], [8, 1])
        a = Buffer(name="buf_a", layout=layout)
        cache_key_kwargs = dict(
            input_nodes=(a,),
            num_stages=1,
            num_warps=4,
            call_sizes=[8, 8],
            prefix_args=0,
            suffix_args=0,
            epilogue_fn=identity,
            epilogue_fn_hash=None,
            tma_store=False,
            tma_load_for_template_epilogue=False,
            transpose_discontiguous_tensor_descriptors_override=None,
            subgraphs=None,
            layout=layout,
            num_consumer_groups=0,
            num_buffers_warp_spec=0,
            kwargs={},
            index_dtype="tl.int32",
        )
        self.assertIsNone(
            GeneratedCodeCache().make_key(workspace_args=ws_args, **cache_key_kwargs)
        )
        self.assertIsNotNone(
            GeneratedCodeCache().make_key(workspace_args=(), **cache_key_kwargs)
        )

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA and Triton")
    @config.patch(
        {
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    def test_bmm_template_cache_aliased_then_distinct_inputs(self):
        """A bmm whose operands alias one buffer must not share generated-code
        cache entries with a bmm over distinct operands of identical layouts.

        def_kernel collapses aliased operands into a single kernel argument,
        so before the aliasing-aware cache key the distinct-operand bmm
        reused the one-argument cached kernels; the class-level
        TritonTemplate.test_cache patch turns that reuse into a hard error.
        See https://github.com/pytorch/pytorch/issues/188069.
        """

        def f(x, a, b):
            return torch.bmm(x, x), torch.bmm(a, b)

        B, N = 2, 128
        with fresh_cache():
            x = torch.randn(B, N, N, device=GPU_TYPE)
            a = torch.randn(B, N, N, device=GPU_TYPE)
            b = torch.randn(B, N, N, device=GPU_TYPE)

            compiled = torch.compile(
                f,
                fullgraph=True,
                dynamic=False,
                mode="max-autotune-no-cudagraphs",
            )
            aliased, distinct = compiled(x, a, b)

            self.assertEqual(aliased, torch.bmm(x, x), atol=0.1, rtol=0.05)
            self.assertEqual(distinct, torch.bmm(a, b), atol=0.1, rtol=0.05)

    @unittest.skipUnless(HAS_GPU, "requires GPU")
    @config.patch(
        {
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    def test_template_cache_keyed_on_index_dtype(self):
        # Symbolic layouts give an int32 and an int64 compile the same key; the
        # class-level TritonTemplate.test_cache patch turns that reuse into an error.

        def f(a, b):
            return a @ b

        with fresh_cache():
            a = torch.randn(64, 32, device=GPU_TYPE)
            b = torch.randn(32, 16, device=GPU_TYPE)
            torch._dynamo.mark_dynamic(a, 0)
            compiled = torch.compile(f, mode="max-autotune-no-cudagraphs")
            self.assertEqual(compiled(a, b), a @ b, atol=0.05, rtol=0.05)

            # Recompile as if the size hint needed int64 indexing.
            reset()
            with (
                config.patch(fx_graph_cache=False),
                mock.patch(
                    "torch._inductor.codegen.simd.SIMDScheduling.can_use_32bit_indexing",
                    return_value=False,
                ),
            ):
                torch._dynamo.mark_dynamic(a, 0)
                compiled = torch.compile(f, mode="max-autotune-no-cudagraphs")
                self.assertEqual(compiled(a, b), a @ b, atol=0.05, rtol=0.05)

    @fresh_cache()
    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
        autotune_fallback_to_aten=False,
    )
    @parametrize("num_decompose_k_splits", (0, 5, 20))
    @parametrize("decompose_k_threshold", (8, 16))
    def test_max_autotune_decompose_k_envvars(
        self, num_decompose_k_splits, decompose_k_threshold
    ):
        shapes = [(32, 32, 32768), (32, 32, 256)]
        for M, N, K in shapes:
            get_k_splits.cache_clear()
            a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
            b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

            with config.patch(
                {
                    "triton.num_decompose_k_splits": num_decompose_k_splits,
                    "triton.decompose_k_threshold": decompose_k_threshold,
                    "triton.decompose_k_min_output_tile_size": 0,
                }
            ):
                compiled_func = torch.compile(lambda a, b: a @ b)
                _, code = run_and_get_code(compiled_func, a, b)

                decompose_count = 0
                for codegen in code:
                    if "benchmark_decompose_k_mm" in codegen:
                        decompose_count += 1

                if (
                    K // M < decompose_k_threshold
                    or K // N < decompose_k_threshold
                    or num_decompose_k_splits == 0
                ):
                    self.assertEqual(decompose_count, 0)
                else:
                    self.assertEqual(
                        decompose_count,
                        len(get_k_splits(M, N, K)),
                    )

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "autotune_fallback_to_aten": False,
            "triton.num_decompose_k_splits": 10,
            "triton.decompose_k_threshold": 8,
        }
    )
    def test_decompose_k_split_filter_choices(self):
        M, N, K = 32, 32, 32768
        get_k_splits.cache_clear()
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        # One output tile needs split >= 16; a 128 KiB workspace allows split <= 32.
        expected_splits = filter_decompose_k_splits(
            get_k_splits(M, N, K), M, N, 64, 16, 128 * 1024
        )
        self.assertEqual(expected_splits, [16, 32])

        compiled_func = torch.compile(lambda a, b: a @ b)
        with mock.patch(
            "torch._inductor.heuristics.template.decompose_k.decompose_k_split_bounds",
            return_value=(16, 128 * 1024),
        ):
            _, code = run_and_get_code(compiled_func, a, b)
        decompose_count = sum("benchmark_decompose_k_mm" in codegen for codegen in code)
        self.assertEqual(decompose_count, len(expected_splits))

    def test_filter_decompose_k_splits(self):
        splits = [2, 4, 8, 16, 32]
        # 16x16 is one 64x64 output tile.
        self.assertEqual(
            filter_decompose_k_splits(splits, 16, 16, 64, 8, 0), [8, 16, 32]
        )
        # 1024x1024 FP32 partials take 4 MiB per split.
        self.assertEqual(
            filter_decompose_k_splits(splits, 1024, 1024, 64, 0, 8 * 1024 * 1024), [2]
        )
        self.assertEqual(filter_decompose_k_splits(splits, 16, 16, 64, 0, 0), splits)
        # Never filter every split away.
        self.assertEqual(filter_decompose_k_splits(splits, 16, 16, 64, 1000, 0), [32])
        self.assertEqual(filter_decompose_k_splits(splits, 1024, 1024, 64, 0, 1), [2])
        self.assertEqual(filter_decompose_k_splits([], 16, 16, 64, 8, 0), [])

    def test_decompose_k_split_bounds(self):
        def bounds_for(device_type, major, num_sms, gfx_arch=""):
            props = mock.Mock(type=device_type, major=major)
            with (
                mock.patch.object(DeviceProperties, "create", return_value=props),
                mock.patch(
                    "torch._inductor.heuristics.template.decompose_k.get_num_sms",
                    return_value=num_sms,
                ),
                mock.patch(
                    "torch._inductor.heuristics.template.decompose_k.rocm_gfx_arch",
                    return_value=gfx_arch,
                ),
            ):
                return decompose_k_split_bounds(torch.device(GPU_TYPE))

        self.assertEqual(bounds_for("cuda", 10, 148), (74, 0))
        self.assertEqual(bounds_for("cuda", 9, 132), (8, 8 * 1024 * 1024))
        self.assertEqual(bounds_for("hip", 9, 304), (0, 0))
        self.assertEqual(bounds_for("hip", 9, 304, "gfx942"), (0, 0))
        self.assertEqual(bounds_for("hip", 9, 256, "gfx950"), (32, 64 * 1024 * 1024))
        self.assertEqual(bounds_for("xpu", None, 64), (0, 0))

    @unittest.skipIf(not is_datacenter_blackwell_arch(), "requires SM100")
    def test_decompose_k_split_bounds_follow_sm_carveout(self):
        # The wave bound counts the SMs the partial kernel gets, not the device's.
        from torch._inductor.utils import get_max_num_sms

        try:
            bounds = []
            for carveout in (None, 20):
                torch._C._set_sm_carveout_experimental(carveout)
                bounds.append(decompose_k_split_bounds(torch.device(GPU_TYPE)))
        finally:
            torch._C._set_sm_carveout_experimental(None)
        self.assertEqual(bounds[0], ((get_max_num_sms() + 1) // 2, 0))
        self.assertEqual(bounds[1], ((get_max_num_sms() - 20 + 1) // 2, 0))

    @unittest.skipIf(
        config.triton.native_matmul,
        "native matmul takes different tuning configs",
    )
    @config.patch(max_autotune=True, max_autotune_gemm_search_space="EXHAUSTIVE")
    def test_max_autotune_exhaustive(self):
        def f(a, b):
            return a @ b

        M, N, K = (1024, 1024, 1024)

        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE, requires_grad=True)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE, requires_grad=True)

        # On ROCm, use ROCmMMTemplateConfigHeuristic; on XPU use XPUMMTemplateConfigHeuristic;
        # otherwise use CUDAMMTemplateConfigHeuristic
        if GPU_TYPE == "xpu":
            config_heuristics = XPUMMTemplateConfigHeuristic()
        elif torch.version.hip:
            config_heuristics = ROCmMMTemplateConfigHeuristic()
        else:
            config_heuristics = CUDAMMTemplateConfigHeuristic()

        # Traditionally, this would be set of all possible configs. The heuristic
        # is a process-wide singleton, so this reaches lowering; restore it after.
        with mock.patch.object(
            config_heuristics,
            "exhaustive_configs",
            [GemmConfig(32, 32, 32, 1, 8, group_m=8)],
        ):
            from torch._dynamo.utils import counters

            compiled_func = torch.compile(f)
            compiled_func(a, b)

            # Only benchmarks 2 choices, aten and the exhaustive triton config
            # Counter can be InductorBenchmarker or TritonBenchmarker
            for counter in counters["inductor"]:
                if "benchmark_gpu" in counter:
                    self.assertEqual(counters["inductor"][counter], 2)

    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
        }
    )
    def test_mm_k_1(self):
        def mm(x, y):
            return x @ y

        for i in range(90, 100):
            torch._dynamo.reset()
            a = torch.randn((i, 1), device=GPU_TYPE, dtype=torch.float32)
            b = torch.randn((1, i), device=GPU_TYPE, dtype=torch.float32)
            compiled_f = torch.compile(mm)

            out, code = run_and_get_code(compiled_f, a, b)
            torch.testing.assert_close(out, mm(a, b), atol=1e-2, rtol=1e-2)

    @parametrize("op", ("mm", "addmm", "bmm", "baddbmm", "mm_plus_mm"))
    @parametrize("max_autotune", (False, True))
    @config.patch(
        {
            "test_configs.max_mm_configs": 4,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "triton.native_matmul": False,
        }
    )
    def test_autotune_gemm_choice_validation(self, op, max_autotune):
        def generate_inputs_and_func(op_name):
            # Base config with just x and w
            base_inputs = [
                torch.randn(128, 256, device=GPU_TYPE),
                torch.randn(256, 128, device=GPU_TYPE),
            ]
            func = torch.mm
            if op_name == "mm":
                # default
                pass
            elif op_name == "addmm":
                # Add bias for addmm
                base_inputs = [torch.randn(128, device=GPU_TYPE)] + base_inputs
                func = torch.addmm
            elif op_name in ["bmm", "baddbmm"]:
                # Override for batch dimensions
                base_inputs[0] = torch.randn(4, 128, 256, device=GPU_TYPE)
                base_inputs[1] = torch.randn(4, 256, 128, device=GPU_TYPE)
                func = torch.bmm
                if op_name == "baddbmm":
                    # Add batch bias
                    base_inputs = [
                        torch.torch.randn(4, 128, 128, device=GPU_TYPE)
                    ] + base_inputs
                    func = torch.baddbmm
            elif op_name == "mm_plus_mm":
                # Add second matrix pair
                base_inputs += [
                    torch.randn(128, 256, device=GPU_TYPE),
                    torch.randn(256, 128, device=GPU_TYPE),
                ]

                def mmpmm(x, w, x2, w2):
                    return torch.mm(x, w) + torch.mm(x2, w2)

                func = mmpmm
            else:
                raise ValueError(f"Unsupported op: {op_name}")
            return base_inputs, func

        choice_types_seen = set()

        def choice_validator(choices):
            for choice in choices:
                choice_types_seen.add(type(choice))
            return choices

        inputs, fn = generate_inputs_and_func(op)

        add_preprocessing_fn(choice_validator)
        try:
            with config.patch({"max_autotune": max_autotune}):
                compiled_fn = torch.compile(fn, dynamic=False)
                compiled_fn(*inputs)

                if max_autotune:
                    self.assertIn(ExternKernelCaller, choice_types_seen)
                    self.assertIn(TritonTemplateCaller, choice_types_seen)
                else:
                    self.assertIn(ExternKernelCaller, choice_types_seen)
                    self.assertNotIn(TritonTemplateCaller, choice_types_seen)
        finally:
            clear_preprocessing_fns()

    @config.patch(
        {"test_configs.max_mm_configs": 4, "max_autotune_gemm_backends": "ATEN,TRITON"}
    )
    @parametrize("max_autotune_enabled", (True, False))
    def test_autotune_layout_optimization(self, max_autotune_enabled):
        """Test that layouts are flexible when every choice is ExternKernelChoice"""

        # we use a proxy here of bias_addmm and max-autotune because this enables us to see
        # multiple choices in both scenarios (bias_addmm, addmm, triton (max-autotune only))
        # and both bias_addmm and addmm are extern kernel choices
        def layout_checker(choices):
            if choices:
                expected_layout = (
                    FixedLayout if max_autotune_enabled else FlexibleLayout
                )
                for choice in choices:
                    self.assertIsInstance(
                        choice.layout,
                        expected_layout,
                        lambda msg: f"{msg}\nExpected {expected_layout.__name__} with max_autotune={max_autotune_enabled}",
                    )
            return choices

        add_preprocessing_fn(layout_checker)

        try:
            bias = torch.randn(64, device=GPU_TYPE)
            x = torch.randn(32, 128, device=GPU_TYPE)
            w = torch.randn(128, 64, device=GPU_TYPE)

            with config.patch({"max_autotune": max_autotune_enabled}):
                compiled_fn = torch.compile(lambda b, x, w: torch.addmm(b, x, w))
                _ = compiled_fn(bias, x, w)
        finally:
            clear_preprocessing_fns(clear_defaults=False)

    @fresh_cache()
    @unittest.skipIf(
        config.triton.native_matmul,
        "native matmul takes different tuning configs",
    )
    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="TRITON",
        autotune_fallback_to_aten=False,
    )
    def test_decompose_k_without_valid_splits_falls_back(self):
        a, b = self._make_matrices(
            M=64,
            K=64,
            N=64,
            dtype=torch.float16,
            device=GPU_TYPE,
            requires_grad=False,
        )
        names: list[str] = []

        def record(choices):
            names.extend(choice.name for choice in choices)
            return choices

        torch._dynamo.reset()
        get_k_splits.cache_clear()
        add_preprocessing_fn(record)
        try:
            with config.patch(
                {
                    "test_configs.max_mm_configs": 1,
                    "triton.decompose_k_threshold": 0,
                    "triton.num_decompose_k_splits": 1,
                }
            ):
                actual = torch.compile(lambda x, y: x @ y)(a, b)
        finally:
            clear_preprocessing_fns(clear_defaults=False)
            get_k_splits.cache_clear()

        self.assertEqual(actual, a @ b)
        self.assertTrue(any(name.startswith("triton_mm") for name in names), names)
        self.assertFalse(
            any(name.startswith("decompose_k_mm") for name in names), names
        )

    @unittest.skipIf(
        config.cpp_wrapper, "decompose_k not supported for cpp_wrapper yet"
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "ignore decompose_k when native matmul codegen",
    )
    @fresh_cache()
    @config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="ATEN,TRITON",
        autotune_fallback_to_aten=False,
    )
    def test_decompose_k_max_k_per_split_numerics(self):
        # With K = 2**18, split 2 (chunks of 131072) misses this tolerance on B200;
        # whether it does depends on the BLAS kernel, so only the bounded path is
        # checked numerically.
        M, N, K = 64, 64, 2**18
        torch.manual_seed(0)
        a = torch.randn(M, K, device=GPU_TYPE).to(torch.bfloat16)
        b = torch.randn(K, N, device=GPU_TYPE).to(torch.bfloat16)
        ref = a.float() @ b.float()

        def compile_decompose_k_only(max_k_per_split):
            names: list[str] = []

            def keep_decompose_k(choices):
                # Also runs for the partial bmm inside the decompose_k subgraph,
                # which has no decompose_k choices; leave that one alone.
                kept = [c for c in choices if c.name.startswith("decompose_k_mm")]
                names.extend(c.name for c in kept)
                return kept or choices

            torch._dynamo.reset()
            get_k_splits.cache_clear()
            add_preprocessing_fn(keep_decompose_k)
            try:
                with config.patch(
                    {
                        "triton.num_decompose_k_splits": 1,
                        "triton.decompose_k_max_k_per_split": max_k_per_split,
                    }
                ):
                    out = torch.compile(lambda x, y: x @ y)(a, b)
            finally:
                clear_preprocessing_fns(clear_defaults=False)
                get_k_splits.cache_clear()
            return out, names

        def within_tolerance(out):
            # bf16 tolerances used by TritonBench accuracy checks
            err = (out.float() - ref).abs()
            return bool((err <= 1e-2 + 1e-1 * ref.abs()).all())

        # Default bound: chunks of at most 16384, so the single split is 16.
        out, names = compile_decompose_k_only(16384)
        self.assertTrue(names, names)
        self.assertTrue(
            all(n.startswith("decompose_k_mm_16_split") for n in names), names
        )
        self.assertTrue(within_tolerance(out))

        # Unbounded: the single split is 2.
        _, names = compile_decompose_k_only(0)
        self.assertTrue(names, names)
        self.assertTrue(
            all(n.startswith("decompose_k_mm_2_split") for n in names), names
        )

    @config.patch(
        {"test_configs.max_mm_configs": 4, "max_autotune_gemm_backends": "TRITON"}
    )
    def test_fixed_layout_at_lowering(self):
        """
        Test that max-autotune with addmm/bmm/mm_plus_mm correctly handles
        padding and maintains correct output strides. Specifically, when matrix
        b with shape (4608, 1490) is padded, its stride should become 1536.
        """

        def mm_func(a, b) -> torch.Tensor:
            a_t = torch.permute(a, [1, 0]).to(torch.bfloat16)
            b_dtype = b.to(torch.bfloat16)
            # Add .to() to make sure that mm could be potentially padded
            # Strides for output are not padded
            return (a_t @ b_dtype).to(torch.float32)

        def addmm_func(a, b, bias) -> torch.Tensor:
            a_t = torch.permute(a, [1, 0]).to(torch.bfloat16)
            b_dtype = b.to(torch.bfloat16)
            bias_dtype = bias.to(torch.bfloat16)
            return torch.addmm(bias_dtype, a_t, b_dtype).to(torch.float32)

        def bmm_func(a, b) -> torch.Tensor:
            a_t = torch.permute(a, [2, 0, 1]).to(torch.bfloat16)
            b_dtype = b.to(torch.bfloat16)
            return torch.bmm(a_t, b_dtype).to(torch.float32)

        def mm_plus_mm_func(a1, b1, a2, b2) -> torch.Tensor:
            a1_t = torch.permute(a1, [1, 0]).to(torch.bfloat16)
            b1_dtype = b1.to(torch.bfloat16)
            a2_t = torch.permute(a2, [1, 0]).to(torch.bfloat16)
            b2_dtype = b2.to(torch.bfloat16)
            return (a1_t @ b1_dtype + a2_t @ b2_dtype).to(torch.float32)

        a = torch.randn((4608, 512), device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn((4608, 1490), device=GPU_TYPE)
        bias = torch.randn(1490, device=GPU_TYPE)

        a_bmm = torch.randn((512, 4608, 8), device=GPU_TYPE, dtype=torch.bfloat16)
        b_bmm = torch.randn((8, 4608, 1490), device=GPU_TYPE)

        # Test mm_plus_mm
        a2 = torch.randn((4608, 512), device=GPU_TYPE, dtype=torch.bfloat16)
        b2 = torch.randn((4608, 1490), device=GPU_TYPE)

        # 1490 padded to 1536, check in template code
        output_code_padding_check = "stride_bk = 1536"
        funcs_and_args = [
            (mm_func, (a, b)),
            (addmm_func, (a, b, bias)),
            (bmm_func, (a_bmm, b_bmm)),
            (mm_plus_mm_func, (a, b, a2, b2)),
        ]

        for f, args in funcs_and_args:
            c_f = torch.compile(f, mode="max-autotune-no-cudagraphs")
            _, code_out = run_and_get_code(c_f, *args)
            FileCheck().check(output_code_padding_check).run(code_out[0])

    @parametrize("k", (15, 16))
    @parametrize("dynamic", (False, True))
    def test_even_k(self, k: int, dynamic: bool):
        M, N = 21, 31
        a = torch.randn((M, k), dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn((k, N), dtype=torch.float16, device=GPU_TYPE)

        if dynamic:
            torch._dynamo.mark_dynamic(a, 1)
            torch._dynamo.mark_dynamic(b, 0)

        with config.patch({"max_autotune": True}), fresh_cache():
            _ = torch.compile(torch.mm)(a, b)
            cache = TritonTemplate.all_templates["mm"]._generated_code_cache._cache
            cache_key = next(iter(cache))

        self.assertObjectIn(k, (15, 16))
        self.assertEqual("'EVEN_K': True" in cache_key, k == 16 and not dynamic)

    @config.patch(
        {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN,TRITON",
            "force_pointwise_cat": True,
        }
    )
    @parametrize("epilogue", (True, False))
    def test_deferred_layout_constraint_cat_fusion(self, epilogue):
        def mm_with_cat(a, b1, b2, d):
            catted_b = torch.cat([b1, b2], dim=1)
            catted_b_add = catted_b + 1.0

            # Not padded at lowering time
            catted_bf16 = catted_b_add.to(torch.bfloat16)

            # bmm1 as output -> no padding occurs, however after fusion
            # the buffer is padded, layout constraint violated
            bmm1 = torch.bmm(a.to(torch.bfloat16), catted_bf16)
            fused = catted_bf16 - d
            if epilogue:
                bmm1_fp32 = bmm1.to(torch.float32)
                return bmm1, bmm1_fp32, fused

            return bmm1, fused

        batch = 32
        m = 512
        k1, k2 = 256, 256
        n = 1490  # Would normally trigger padding (1490 -> 1536)

        a = torch.randn(batch, m, k1 + k2, device=GPU_TYPE)
        b1 = torch.randn(batch, k1, n, device=GPU_TYPE)
        b2 = torch.randn(batch, k2, n, device=GPU_TYPE)
        d = torch.cat([b1, b2], dim=1).to(torch.bfloat16)

        with (
            fresh_cache(),
            mock.patch.object(
                AlgorithmSelectorCache,
                "benchmark_choice",
                mock_benchmark_choice_wrapper(aten_time=1.0, triton_time=0.1),
            ),
        ):
            compiled = torch.compile(mm_with_cat, mode="max-autotune-no-cudagraphs")
            _, code = run_and_get_code(compiled, a, b1, b2, d)

            # Despite Triton being 10x faster in benchmarks, the layout conflict
            # should force fallback to extern_kernels.bmm
            FileCheck().check_not("triton_tem").run(code[0])

    @parametrize("always_freeze", [True, False])
    def test_mm_layout_freezing_behavior(self, always_freeze):
        """Test that mm layout freezing behavior depends on always_freeze_layout.

        When always_freeze_layout=True, FlexibleLayout should be frozen to FixedLayout.
        When always_freeze_layout=False (default), FlexibleLayout should remain flexible
        and use layout constraints instead.
        """
        from torch._inductor import ir
        from torch._inductor.kernel.mm import mm_template
        from torch._inductor.select_algorithm import TritonTemplateKernel

        flexible_layout_called = False
        orig_stride_call = TritonTemplateKernel.get_stride_and_maybe_freeze_layout

        def tracking_get_stride(self, node):
            nonlocal flexible_layout_called
            flexible_layout = isinstance(node.data.layout, ir.FlexibleLayout)
            result = orig_stride_call(self, node)
            if flexible_layout:
                flexible_layout_called = True
                if always_freeze:
                    if not isinstance(node.data.layout, ir.FixedLayout):
                        raise AssertionError(
                            f"Expected FixedLayout, got {type(node.data.layout)}"
                        )
                else:
                    if not isinstance(node.data.layout, ir.FlexibleLayout):
                        raise AssertionError(
                            f"Expected FlexibleLayout, got {type(node.data.layout)}"
                        )
            return result

        def fn(x, y):
            # Add intermediate computation to create FlexibleLayout buffer
            x = x + 1
            return torch.mm(x, y)

        M, K, N = 256, 128, 256
        x = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        y = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)

        # Save original value to restore later
        original_always_freeze = mm_template.always_freeze_layout

        with (
            fresh_cache(),
            patch.object(
                TritonTemplateKernel,
                "get_stride_and_maybe_freeze_layout",
                tracking_get_stride,
            ),
            config.patch({"test_configs.max_mm_configs": 1}),
        ):
            torch._dynamo.reset()
            mm_template.always_freeze_layout = always_freeze
            try:
                # Temporarily set always_freeze_layout on mm_template
                mm_template.always_freeze_layout = always_freeze
                compiled_f = torch.compile(fn, mode="max-autotune")
                compiled_f(x, y)
            finally:
                # Restore original value
                mm_template.always_freeze_layout = original_always_freeze

        self.assertTrue(flexible_layout_called)

    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 1,
        }
    )
    def test_deffered_layout_constraint_reintepret(self):
        batch, m, k, n = 4608, 40, 112, 1119

        # Shape: batch x m x k (contiguous)
        a = torch.randn(batch, m, k, dtype=torch.bfloat16, device=GPU_TYPE)

        padded_batch_stride = k * n + 48
        b = torch.empty_strided(
            size=(batch, k, n),
            stride=(padded_batch_stride, 1, k),
            dtype=torch.bfloat16,
            device=GPU_TYPE,
        )
        b.copy_(torch.randn_like(b))
        c = torch.randn(batch, k, m, dtype=torch.bfloat16, device=GPU_TYPE)

        def fn(a, b, c):
            # Apply a pointwise op to b to make it FlexibleLayout in Inductor
            # This ensures Inductor doesn't treat it as a fixed/external layout
            # Ends up double padding
            b_flex = b + 0
            return (
                torch.bmm(a, b_flex).to(torch.float32),
                b + 1.0,
                torch.bmm(b_flex.permute(0, 2, 1), c).to(torch.float32),
            )

        with (
            mock.patch(
                "torch._inductor.autotune_process.run_autotune_in_subprocess",
                mock_benchmark_choice_wrapper(aten_time=1.0, triton_time=0.1),
            ),
            mock.patch.object(
                AlgorithmSelectorCache,
                "benchmark_choice",
                mock_benchmark_choice_wrapper(aten_time=1.0, triton_time=0.1),
            ),
        ):
            compiled_fn = torch.compile(fn)

            # Previously would CUDA IMA
            _, code = run_and_get_code(compiled_fn, a, b, c)

            FileCheck().check("triton_tem_fused").run(code[0])

    @config.patch(
        {
            "max_autotune": True,
        }
    )
    def test_deffered_layout_constraint_mm_cat_mm(self):
        def mm_cat_mm(t1, t2, t3, t4):
            add = t2 + 1
            matmul1 = torch.matmul(t1, add)
            cat = torch.cat((t3, add), dim=1)
            matmul2 = torch.matmul(t4, add)
            return matmul1, cat, matmul2

        B = 3072
        M = 128
        K = 144
        N = 160
        P = 96
        t1 = torch.randn(B, M, K, device=GPU_TYPE, dtype=torch.float16)
        t2 = torch.randn(B, K, N, device=GPU_TYPE, dtype=torch.float16)
        t3 = torch.randn(B, P, N, device=GPU_TYPE, dtype=torch.float16)
        t4 = torch.randn(B, M, K, device=GPU_TYPE, dtype=torch.float16)

        args = (t1, t2, t3, t4)

        compiled_fn = torch.compile(mm_cat_mm)

        run_and_get_code(compiled_fn, *args)

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @unittest.skipIf(
        not SM90OrLater, "Requires SM90+ (H100/B200) for sufficient GPU memory"
    )
    @largeTensorTest("10 GB", device=GPU_TYPE)
    def test_max_autotune_mm_large_input_tensor_int64_indexing(self):
        """
        Test mm with input tensor exceeding 2^31 elements.
        Regression test for https://github.com/pytorch/pytorch/issues/171389
        When input tensor storage exceeds 2^31 elements, tl.arange() must be
        cast to INDEX_DTYPE (int64) to avoid integer overflow in pointer arithmetic.
        """

        def mm(a, b):
            return torch.mm(a, b)

        M, K, N = 1280, 65536, 65536
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)

        self.assertTrue(
            b.numel() > 2**31 - 1,
            lambda msg: f"{msg}\nTest requires tensor with >2^31 elements, got {b.numel()}",
        )

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": r"^triton_mm_",
            }
        ):
            result = torch.compile(mm)(a, b)

        torch.testing.assert_close(result, torch.mm(a, b), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @unittest.skipIf(
        not SM90OrLater, "Requires SM90+ (H100/B200) for sufficient GPU memory"
    )
    @largeTensorTest("6 GB", device=GPU_TYPE)
    def test_max_autotune_grouped_mm_large_input_tensor_int64_indexing(self):
        def grouped_mm(a, b, offs):
            return torch._grouped_mm(a, b.transpose(-2, -1), offs=offs)

        # G*N*K == 2**31: smallest size triggering int64 INDEX_DTYPE
        # while max_offset (== numel - 1) still fits int32, so TMA
        # stays enabled.
        G, M, N, K = 8, 128, 16384, 16384
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(G, N, K, device=GPU_TYPE, dtype=torch.bfloat16)
        offs = torch.arange(M // G, M + 1, M // G, device=GPU_TYPE, dtype=torch.int32)

        self.assertEqual(b.numel(), 2**31)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": r"^triton_grouped_mm",
            }
        ):
            result = torch.compile(grouped_mm)(a, b, offs)

        torch.testing.assert_close(result, grouped_mm(a, b, offs), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @unittest.skipIf(
        not SM90OrLater, "Requires SM90+ (H100/B200) for sufficient GPU memory"
    )
    @largeTensorTest("6 GB", device=GPU_TYPE)
    def test_max_autotune_grouped_mm_large_input_tensor_tma_disabled(self):
        # Grouped mm whose TMA descriptor max offset exceeds
        # int32_max; USE_TMA_LOAD must be disabled and the non-TMA
        # fallback still correct.
        def grouped_mm(a, b, offs):
            return torch._grouped_mm(a, b.transpose(-2, -1), offs=offs)

        G, M, N, K = 8, 128, 16384, 16512
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(G, N, K, device=GPU_TYPE, dtype=torch.bfloat16)
        offs = torch.arange(M // G, M + 1, M // G, device=GPU_TYPE, dtype=torch.int32)

        self.assertGreater(b.numel(), 2**31)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": r"^triton_grouped_mm",
            }
        ):
            result = torch.compile(grouped_mm)(a, b, offs)

        torch.testing.assert_close(result, grouped_mm(a, b, offs), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @largeTensorTest("6 GB", device=GPU_TYPE)
    def test_max_autotune_mm_large_storage_offset_i64_indexing(self):
        """
        Test mm with input having dynamic storage offset exceeding i32 range.
        When a dynamic-shaped input is a slice with offset proportional to
        the dynamic dim (e.g., offset=70000*s6), the ks parameter in the
        triton template signature must use i64 to avoid overflow in pointer
        arithmetic like `A = arg_A + 70000*ks0`.
        """

        def mm(x, w):
            batch = x.shape[0] // 8
            a = x[7 * batch :]
            return torch.mm(a, w)

        K, N = 10000, 32
        batch = 32768
        x = torch.randn(8 * batch, K, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(K, N, device=GPU_TYPE, dtype=torch.bfloat16)

        expected_offset = 7 * batch * K
        self.assertTrue(
            expected_offset > 2**31 - 1,
            lambda msg: f"{msg}\nTest requires offset > i32_max, got {expected_offset}",
        )

        torch._dynamo.mark_dynamic(x, 0)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": r"^triton_mm_",
            }
        ):
            result = torch.compile(mm)(x, w)

        a = x[7 * batch :]
        torch.testing.assert_close(result, torch.mm(a, w), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @skipIfXpu
    @parametrize("view_offset,shift,extern_offset", ((-2048, 2048, 0), (2048, 0, 2048)))
    def test_max_autotune_mm_rebased_storage_offset_input(
        self, view_offset, shift, extern_offset
    ):
        """
        Regression test for https://github.com/pytorch/pytorch/issues/200810.
        as_strided storage offsets are relative to the input's storage, so a
        view of an input gets rebased to a data-pointer-relative layout offset
        that can point outside the input's own allocation: -2048 for
        x[2048:].as_strided((64, 32), (32, 1), 0) and 2048 for
        x[:2048].as_strided((64, 32), (32, 1), 2048). Kernels fold that offset
        into their own pointer arithmetic, and eager as_strided rejects the
        negative case, so the benchmark inputs have to be materialized with a
        data pointer at the same relative position in a big enough allocation.
        """
        start = 2048 if view_offset < 0 else 0
        as_strided_offset = max(view_offset, 0)
        x = torch.arange(4096, device=GPU_TYPE, dtype=torch.float32)[
            start : start + 2048
        ]
        w = torch.ones(32, 64, device=GPU_TYPE)

        def mm(a, b):
            return torch.mm(a.as_strided((64, 32), (32, 1), as_strided_offset), b)

        autotune_args = []
        orig_get_inputs = AlgorithmSelectorCache.get_inputs.__func__

        def spy(cls, *args, **kwargs):
            inputs = orig_get_inputs(cls, *args, **kwargs)
            autotune_args.append(inputs)
            return inputs

        with (
            mock.patch.object(AlgorithmSelectorCache, "get_inputs", classmethod(spy)),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                }
            ),
        ):
            result = torch.compile(mm, fullgraph=True)(x, w)

        torch.testing.assert_close(result, mm(x, w), rtol=1e-2, atol=1e-2)

        self.assertTrue(autotune_args, "autotuning did not build benchmark inputs")
        # The fake input has to satisfy as_strided with the data pointer placed
        # where the kernel's folded offset expects it: shift elements in front,
        # then enough storage for the view on either side of the buffer.
        fake_x = autotune_args[0].triton.input_tensors[0]
        fake_items = fake_x.untyped_storage().size() // fake_x.element_size()
        ptr_off = (
            fake_x.data_ptr() - fake_x.untyped_storage().data_ptr()
        ) // fake_x.element_size()
        buffer_span = compute_required_storage_length((2048,), (1,), 0)
        view_span = compute_required_storage_length((64, 32), (32, 1), 0)
        self.assertEqual(fake_x.storage_offset(), shift)
        self.assertEqual(ptr_off, shift)
        # The kernel indexes the whole view, so the storage covers the buffer as
        # well as the view, whichever reaches further past the data pointer.
        self.assertEqual(fake_items, shift + max(buffer_span, view_span))
        # The aten input stays a view at the rebased offset, backed by a base
        # that also covers the input's own allocation.
        extern_x = autotune_args[0].extern.input_tensors[0]
        self.assertEqual(tuple(extern_x.size()), (64, 32))
        self.assertEqual(tuple(extern_x.stride()), (32, 1))
        self.assertEqual(extern_x.storage_offset(), extern_offset)
        self.assertEqual(
            extern_x.untyped_storage().size() // extern_x.element_size(), 4096
        )

    @fresh_cache()
    @skipIfXpu
    def test_max_autotune_negative_offset_layout(self):
        """
        Regression test for https://github.com/pytorch/pytorch/issues/200810.
        A layout with a negative offset that is not a view of anything reaches
        benchmark_example_value with the same negative value as both extra_size
        and view_offset. Its storage still has to be allocated: a negative
        offset means the buffer has no leading region, not that it needs less.
        """
        from torch._inductor import ir

        captured = {}

        def patched_lowering(*args, **kwargs):
            layout = ir.FixedLayout(
                torch.device(GPU_TYPE), torch.float32, [64, 32], [32, 1], -2048
            )
            captured["example"] = AlgorithmSelectorCache.benchmark_example_value(layout)
            return orig_add_lowering(*args, **kwargs)

        orig_add_lowering = torch._inductor.lowering.lowerings[aten.add.Tensor]
        with patch.dict(
            torch._inductor.lowering.lowerings,
            {aten.add.Tensor: patched_lowering},
        ):
            torch.compile(lambda x: x + 1)(
                torch.randn(64, 32, device=GPU_TYPE, dtype=torch.float32)
            )

        example = captured["example"]
        self.assertEqual(tuple(example.size()), (64, 32))
        # The data pointer is shifted in by -offset so the view can start at 0.
        self.assertEqual(example.storage_offset(), 2048)
        self.assertGreaterEqual(
            example.untyped_storage().size() // example.element_size(),
            2048 + compute_required_storage_length((64, 32), (32, 1), 0),
        )

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @unittest.skipIf(
        not SM90OrLater, "Requires SM90+ (H100/B200) for sufficient GPU memory"
    )
    @largeTensorTest("10 GB", device=GPU_TYPE)
    def test_max_autotune_mm_large_output_tensor_int32_overflow(self):
        """
        Test mm with output tensor exceeding 2^32 elements.
        Regression test for https://github.com/pytorch/pytorch/issues/171389
        When M * N >= 2^32, the early exit check `if M * N == 0` can overflow
        to 0 in int32 arithmetic, causing the kernel to return immediately
        with all-zero output.
        """

        def mm(a, b):
            return torch.mm(a, b)

        M, K, N = 65536, 32, 65536
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)

        self.assertTrue(
            M * N >= 2**32,
            lambda msg: f"{msg}\nTest requires M*N >= 2^32 for overflow, got {M * N}",
        )

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "test_configs.autotune_choice_name_regex": r"^triton_mm_",
            }
        ):
            result = torch.compile(mm)(a, b)

        torch.testing.assert_close(result, torch.mm(a, b), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @skipIfXpu
    @unittest.skipIf(TEST_WITH_ROCM, "Test requires CUDA")
    @unittest.skipIf(
        not SM90OrLater, "Requires SM90+ (H100/B200) for sufficient GPU memory"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "Hopper-style mm_persistent_tma template is shadowed by the Blackwell warp-specialized TMA template on data-center Blackwell.",
    )
    @largeTensorTest("10 GB", device=GPU_TYPE)
    def test_max_autotune_mm_persistent_tma_large_input_tensor_int64_indexing(self):
        """
        Test persistent TMA mm with input tensor exceeding 2^31 elements.
        Regression test for https://github.com/pytorch/pytorch/issues/171389.
        Triton TMA descriptors require 32-bit block offsets even when the
        surrounding kernel uses int64 indexing.
        """

        def mm(a, b):
            return torch.mm(a, b)

        M, K, N = 1280, 65536, 65536
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)

        self.assertTrue(
            b.numel() > 2**31 - 1,
            lambda msg: f"{msg}\nTest requires tensor with >2^31 elements, got {b.numel()}",
        )

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": "1",
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tma",
            }
        ):
            result = torch.compile(mm)(a, b)

        torch.testing.assert_close(result, torch.mm(a, b), rtol=1e-2, atol=1e-2)

    @fresh_cache()
    @config.patch(
        {
            "max_autotune": True,
            "test_configs.max_mm_configs": 1,
        }
    )
    def test_deferred_layout_constraint_reinterpret_3d(self):
        batch, m, k, n = 32, 40, 1053, 40
        batch_stride = 42176

        a = torch.randn(batch, m, k, dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.empty_strided(
            size=(batch, k * n),
            stride=(batch_stride, 1),
            dtype=torch.bfloat16,
            device=GPU_TYPE,
        )
        b.copy_(torch.randn_like(b))
        c = torch.randn(batch, n, m, dtype=torch.bfloat16, device=GPU_TYPE)
        idx0 = torch.tensor([0], device=GPU_TYPE)
        idx1 = torch.tensor([0], device=GPU_TYPE)
        value = torch.zeros(1, dtype=torch.bfloat16, device=GPU_TYPE)

        def fn(a, b, c, idx0, idx1, value):
            # Mirror the 2D regression first: a simple pointwise op gives us a
            # rank-2 FlexibleLayout. Then force that 2D value to realize before
            # reinterpreting it as the rank-3 view from the original repro.
            b_flex_2d = b + 0
            b_flex_2d = aten.index_put.default(b_flex_2d, (idx0, idx1), value, False)
            b_view_3d = b_flex_2d.view(batch, k, n)
            return (
                torch.bmm(a, b_view_3d).to(torch.float32),
                b_flex_2d + 1.0,
                torch.bmm(b_view_3d, c).to(torch.float32),
            )

        with (
            mock.patch(
                "torch._inductor.autotune_process.run_autotune_in_subprocess",
                mock_benchmark_choice_wrapper(aten_time=1.0, triton_time=0.1),
            ),
            mock.patch.object(
                AlgorithmSelectorCache,
                "benchmark_choice",
                mock_benchmark_choice_wrapper(aten_time=1.0, triton_time=0.1),
            ),
        ):
            compiled_fn = torch.compile(fn)
            _, code = run_and_get_code(compiled_fn, a, b, c, idx0, idx1, value)
            FileCheck().check("triton_tem_fused").run(code[0])

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/182093")
    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @parametrize("use_addmm", (False, True))
    def test_triton_gemm_epilogue_fusion_truncates_accumulator(self, dtype, use_addmm):
        """
        Verify that Triton GEMM epilogue fusion properly truncates the fp32
        accumulator to the output dtype before performing epilogue operations.

        When epilogue fusion is enabled and acc_dtype (fp32) differs from
        output_dtype (fp16/bf16), the generated code should:
        1. Downcast from fp32 to output dtype (truncation)
        2. Upcast back to fp32 for epilogue computation

        For float32, acc_dtype equals output_dtype so no truncation is needed.

        For addmm, verify that the bias addition happens in full precision
        BEFORE truncation (truncation should NOT be on acc directly).
        """
        if use_addmm:

            def fn(x, bias):
                return torch.addmm(bias, x, x).relu() - 1.0
        else:

            def fn(x):
                return (x @ x).relu() - 1.0

        x = torch.randn(128, 128, dtype=dtype, device=GPU_TYPE)
        bias = torch.randn(128, dtype=dtype, device=GPU_TYPE) if use_addmm else None

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "Triton",
                "epilogue_fusion": True,
                "benchmark_template_fusion": False,
            }
        ):
            if use_addmm:
                out, code = run_and_get_code(torch.compile(fn), x, bias)
                expected = fn(x, bias)
            else:
                out, code = run_and_get_code(torch.compile(fn), x)
                expected = fn(x)

        tol = 5e-2 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

        kernel_name = (
            "triton_tem_fused_addmm_relu_sub"
            if use_addmm
            else "triton_tem_fused_mm_relu_sub"
        )
        FileCheck().check(kernel_name).run(code[0])

        # Verify the epilogue has the downcast (fp32 -> fp16/bf16) followed
        # by upcast (fp16/bf16 -> fp32) pattern for proper truncation.
        # For addmm, truncation should happen AFTER bias add, not on acc directly.
        triton_dtype = "tl.float16" if dtype == torch.float16 else "tl.bfloat16"
        if dtype in (torch.float16, torch.bfloat16):
            if use_addmm:
                # For addmm: truncation should happen on result of bias add,
                # NOT on acc directly (which would mean truncation before bias add)
                self.assertNotIn(f"acc.to({triton_dtype})", code[0])
                FileCheck().check(f".to({triton_dtype})").check(".to(tl.float32)").run(
                    code[0]
                )
            else:
                FileCheck().check(f"acc.to({triton_dtype})").check(
                    ".to(tl.float32)"
                ).run(code[0])
        else:
            # float32: no truncation casts since acc_dtype == output_dtype
            self.assertNotIn("acc.to(tl.float16)", code[0])
            self.assertNotIn("acc.to(tl.bfloat16)", code[0])

        # Verify that fused epilogue produces bitwise identical results to unfused
        torch._dynamo.reset()
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "Triton",
                "epilogue_fusion": False,
                "benchmark_template_fusion": False,
            }
        ):
            if use_addmm:
                out_unfused, code_unfused = run_and_get_code(torch.compile(fn), x, bias)
            else:
                out_unfused, code_unfused = run_and_get_code(torch.compile(fn), x)

        FileCheck().check_not(kernel_name).run(code_unfused[0])
        if GPU_TYPE == "xpu" and dtype == torch.float16:
            torch.testing.assert_close(out, out_unfused, atol=5e-4, rtol=5e-4)
        else:
            self.assertEqual(out, out_unfused)

    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @parametrize("use_addmm", (False, True))
    def test_triton_gemm_no_epilogue_no_truncation_casts(self, dtype, use_addmm):
        """
        Verify that Triton GEMM without epilogue fusion does not have
        truncation casts in the epilogue.

        When there are no fused epilogue operations, the accumulator should
        be stored directly without explicit truncation/upcast pattern.
        """
        if use_addmm:

            def fn(x, bias):
                return torch.addmm(bias, x, x)

        else:

            def fn(x):
                return x @ x

        x = torch.randn(128, 128, dtype=dtype, device=GPU_TYPE)
        bias = torch.randn(128, dtype=dtype, device=GPU_TYPE) if use_addmm else None

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "Triton",
                "epilogue_fusion": True,
                "benchmark_template_fusion": False,
            }
        ):
            if use_addmm:
                out, code = run_and_get_code(torch.compile(fn), x, bias)
                expected = fn(x, bias)
            else:
                out, code = run_and_get_code(torch.compile(fn), x)
                expected = fn(x)

        # float32 needs looser tolerance due to TF32 precision differences
        tol = 5e-2 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(out, expected, atol=tol, rtol=tol)

        # Verify we got a Triton template
        kernel_name = "triton_tem_fused_addmm" if use_addmm else "triton_tem_fused_mm"
        FileCheck().check(kernel_name).run(code[0])

        # No truncation casts should exist since there are no fused epilogue ops
        self.assertNotIn("acc.to(tl.float16)", code[0])
        self.assertNotIn("acc.to(tl.bfloat16)", code[0])


@instantiate_parametrized_tests
class TestTemplateConfigPruning(TestCase):
    """Test class for pruning logic in GEMM autotuning."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Initialize heuristics once for all tests. Registration is
        # device-conditional, so the registry is the only reliable source for
        # the heuristic class the compiler will actually use.
        def _registered_heuristic(template_uid, op_name):
            heuristic_cls = get_registered_heuristic_class(
                template_uid, GPU_TYPE, op_name
            )
            return heuristic_cls() if heuristic_cls is not None else None

        # Mirrors the persistent-template selection in tuned_mm/tuned_addmm.
        if has_datacenter_blackwell_tma_device():
            cls.persistent_template_uid = blackwell_ws_persistent_tma_mm_template.uid
        elif torch.version.hip is not None:
            cls.persistent_template_uid = persistent_mm_template.uid
        else:
            cls.persistent_template_uid = persistent_tma_mm_template.uid

        cls.addmm_heuristic = _registered_heuristic(mm_template.uid, "addmm")
        cls.mm_heuristic = _registered_heuristic(mm_template.uid, "mm")
        cls.addmm_persistent_heuristic = _registered_heuristic(
            cls.persistent_template_uid, "addmm"
        )
        cls.mm_persistent_heuristic = _registered_heuristic(
            cls.persistent_template_uid, "mm"
        )

        cls.pinned_heuristic_classes = {}

        block_sizes = [64, 128, 256]
        num_stages = [4, 5]
        from itertools import product

        gemm_config_cls = GemmConfig
        gemm_config_kwargs = {}
        if has_datacenter_blackwell_tma_device():
            gemm_config_cls = BlackwellGPUGemmConfig
            gemm_config_kwargs = {
                "epilogue_subtile": 2,
                "warp_specialize": True,
                "flatten": True,
            }
        cls.gemm_configs = [
            gemm_config_cls(BLOCK_M, BLOCK_N, BLOCK_K, stage, 8, **gemm_config_kwargs)
            for BLOCK_M, BLOCK_N, BLOCK_K, stage in product(
                block_sizes, block_sizes, block_sizes, num_stages
            )
            # Don't test for very large block sizes nor very small ones
            if BLOCK_M + BLOCK_N + BLOCK_K < 512 and BLOCK_M + BLOCK_N + BLOCK_K > 192
        ]

    @staticmethod
    def has_persistent_template_support():
        """Whether the compiler will select a persistent GEMM template here.

        HIP has no device-side TMA but still runs a non-TMA persistent kernel,
        so the persistent path is live there despite has_triton_cuda_tma_device().
        """
        return torch.version.hip is not None or has_triton_cuda_tma_device()

    def pinned_heuristic_class(self, heuristic):
        """Return the pinned subclass of ``heuristic``'s class, built once.

        BaseHeuristicSingleton keys its instance cache on the class object and
        never evicts, so a class per test method would leak an entry per method.
        """
        base_cls = type(heuristic)
        pinned = self.pinned_heuristic_classes.get(base_cls)
        if pinned is None:
            pinned = type(f"Pinned{base_cls.__name__}", (base_cls,), {})
            self.pinned_heuristic_classes[base_cls] = pinned
        return pinned

    def template_pairs(self, op_name, use_persistent):
        """Return the (active, disabled) template/op pairs for this variant.

        Every GEMM template other than the one under test is disabled so that a
        single config reaches the autotuner. The uids are deduplicated because
        the persistent template is ``persistent_mm_template`` on HIP.
        """
        active_uid = self.persistent_template_uid if use_persistent else mm_template.uid
        all_uids = dict.fromkeys(
            (
                mm_template.uid,
                self.persistent_template_uid,
                persistent_mm_template.uid,
            )
        )
        disabled = [(uid, op_name) for uid in all_uids if uid != active_uid]
        return (active_uid, op_name), disabled

    @contextlib.contextmanager
    def pruning_config_context(self):
        """Context manager for shared memory pruning configuration."""
        with (
            config.patch(
                {
                    "max_autotune_prune_choices_based_on_shared_mem": False,
                    "triton.enable_persistent_tma_matmul": True,
                    "inductor_default_autotune_warmup": 0,
                    "inductor_default_autotune_rep": 1,
                }
            ),
            fresh_cache(),
        ):
            yield

    def create_test_tensors(
        self,
        M,
        N,
        K,
        include_bias=False,
        dtype=torch.bfloat16,
        mat1_transposed=False,
        mat2_transposed=False,
    ):
        if mat1_transposed:
            mat1 = torch.randn(K, M, dtype=dtype, device=GPU_TYPE).t()
        else:
            mat1 = torch.randn(M, K, dtype=dtype, device=GPU_TYPE)

        if mat2_transposed:
            mat2 = torch.randn(N, K, dtype=dtype, device=GPU_TYPE).t()
        else:
            mat2 = torch.randn(K, N, dtype=dtype, device=GPU_TYPE)

        if include_bias:
            bias_1d = torch.randn(N, dtype=dtype, device=GPU_TYPE)
            return bias_1d, mat1, mat2
        return mat1, mat2

    def test_max_autotune_prune_choices(self):
        def mm(x, y):
            return x @ y

        M, K, N = (3, 3, 3)

        x = torch.rand([M, K], device=GPU_TYPE, dtype=torch.float32)
        y = torch.rand([K, N], device=GPU_TYPE, dtype=torch.float32)

        compiled_f = torch.compile(mm, mode="max-autotune")
        compiled_f(x, y)

        self.assertEqual(
            counters["inductor"]["select_algorithm_num_precompilation_exceptions"], 0
        )

    @skipIfXpu(msg="Missing device_properties shared_memory_per_block on xpu.")
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("mat1_transposed", (False, True))
    @parametrize("mat2_transposed", (False, True))
    @parametrize("use_tma", (False, True))
    def test_shared_memory_pruning_addmm(
        self,
        dtype: torch.dtype,
        mat1_transposed: bool,
        mat2_transposed: bool,
        use_tma: bool,
    ):
        """Test shared memory pruning for addmm operation."""

        # use_tma selects the persistent variant, which on ROCm is not TMA.
        # Parametrize name kept so test ids in slow_tests.json stay valid.
        if use_tma and (
            dtype == torch.float32 or not self.has_persistent_template_support()
        ):
            return

        def addmm_op(bias, mat1, mat2):
            return torch.addmm(bias, mat1, mat2)

        M, K, N = 512, 512, 512
        bias_1d, mat1, mat2 = self.create_test_tensors(
            M,
            N,
            K,
            include_bias=True,
            dtype=dtype,
            mat1_transposed=mat1_transposed,
            mat2_transposed=mat2_transposed,
        )
        dtype_size = mat1.dtype.itemsize

        heuristic = self.addmm_persistent_heuristic if use_tma else self.addmm_heuristic
        active_pair, disabled_pairs = self.template_pairs("addmm", use_tma)

        if heuristic is None:
            self.skipTest(f"No heuristic registered for {active_pair} on {GPU_TYPE}")

        shared_memory_checker_opts = get_shared_memory_checker_opts("addmm", dtype_size)

        self.run_op_shared_mem_pruning_check(
            heuristic,
            addmm_op,
            (bias_1d, mat1, mat2),
            dtype_size,
            shared_memory_checker_opts,
            active_pair,
            disabled_pairs,
        )

    @skipIfXpu(msg="Missing device_properties shared_memory_per_block on xpu.")
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("mat1_transposed", (False, True))
    @parametrize("mat2_transposed", (False, True))
    @parametrize("use_tma", (False, True))
    def test_shared_memory_pruning_mm(
        self,
        dtype: torch.dtype,
        mat1_transposed: bool,
        mat2_transposed: bool,
        use_tma: bool,
    ):
        if use_tma and (
            dtype == torch.float32 or not self.has_persistent_template_support()
        ):
            return

        def mm_op(mat1, mat2):
            return mat1 @ mat2

        M, K, N = 512, 512, 512
        mat1, mat2 = self.create_test_tensors(
            M,
            N,
            K,
            include_bias=False,
            dtype=dtype,
            mat1_transposed=mat1_transposed,
            mat2_transposed=mat2_transposed,
        )
        dtype_size = mat1.dtype.itemsize

        heuristic = self.mm_persistent_heuristic if use_tma else self.mm_heuristic
        active_pair, disabled_pairs = self.template_pairs("mm", use_tma)

        if heuristic is None:
            self.skipTest(f"No heuristic registered for {active_pair} on {GPU_TYPE}")

        shared_memory_checker_opts = get_shared_memory_checker_opts("mm", dtype_size)

        self.run_op_shared_mem_pruning_check(
            heuristic,
            mm_op,
            (mat1, mat2),
            dtype_size,
            shared_memory_checker_opts,
            active_pair,
            disabled_pairs,
        )

    def run_op_shared_mem_pruning_check(
        self,
        heuristic,
        op,
        inputs,
        dtype_size,
        shared_memory_checker_opts,
        active_pair,
        disabled_pairs,
    ):
        exceeds_checker = heuristic._get_exceeding_shared_memory_checker(
            **shared_memory_checker_opts
        )
        if exceeds_checker is None:
            self.skipTest("Device does not support shared memory size query")
        pinned_heuristic_cls = self.pinned_heuristic_class(heuristic)
        seen_pinned = set()
        for c in self.gemm_configs:
            # ROCmConfigHeuristic._filter_configs rewrites num_stages in place (to 2
            # on HIP), so measure the post-filter copy: that is what gets compiled.
            filtered = heuristic._filter_configs([dataclasses.replace(c)])
            if not filtered:
                continue
            pinned = filtered[0]
            # On ROCm that collapses the [4, 5] stage axis into duplicates.
            key = dataclasses.astuple(pinned)
            if key in seen_pinned:
                continue
            seen_pinned.add(key)

            smem_estimation = heuristic.get_shared_memory_estimation(
                pinned, dtype_size, **shared_memory_checker_opts
            )
            pinned_heuristic_cls().mm_configs = [pinned]
            exceeds = exceeds_checker(pinned, dtype_size)

            original_precompile = CachingAutotuner.precompile
            original_autotune = AlgorithmSelectorCache.autotune

            captured_smem = 0
            triton_compilation_fails = True
            triton_choice_count = 0

            def mock_precompile(self, *args, **kwargs):
                original_precompile(self, *args, **kwargs)
                # Access compile_results after precompilation
                for result in self.compile_results:
                    # Get shared memory from the compiled kernel
                    kernel = result.kernel
                    shared_mem = (
                        kernel.shared
                        if hasattr(kernel, "shared")
                        else kernel.metadata.shared
                    )
                    nonlocal captured_smem
                    captured_smem = max(captured_smem, shared_mem)

            def mock_autotune(self, *args, **kwargs):
                timings = original_autotune(self, *args, **kwargs)
                nonlocal triton_compilation_fails, triton_choice_count
                # max, so a second autotune call cannot mask a first.
                triton_choice_count = max(
                    triton_choice_count,
                    sum(isinstance(caller, TritonTemplateCaller) for caller in timings),
                )
                for caller, t in timings.items():
                    if isinstance(caller, TritonTemplateCaller) and t != float("inf"):
                        triton_compilation_fails = False
                return timings

            with (
                self.pruning_config_context(),
                # Swaps the registry entry and clears the heuristic cache; this
                # is what makes the pinned config reach the compiler.
                override_template_heuristics(
                    device_type=GPU_TYPE,
                    template_op_pairs=[active_pair],
                    override_heuristic_class=pinned_heuristic_cls,
                ),
                # Disable sibling templates so only the config under test runs.
                override_template_heuristics(
                    device_type=GPU_TYPE,
                    template_op_pairs=disabled_pairs,
                ),
                mock.patch.object(CachingAutotuner, "precompile", mock_precompile),
                mock.patch.object(AlgorithmSelectorCache, "autotune", mock_autotune),
            ):
                torch._dynamo.reset()
                counters.clear()
                compiled_fn = torch.compile(op, mode="max-autotune")
                run_and_get_code(compiled_fn, *inputs)

            # Guard the restriction itself; if it silently stops applying, the
            # assertions below compare against an unrelated kernel. Not ==1:
            # a config that overflows shared memory fails to precompile and is
            # pruned before benchmarking, which is what the branch below tests.
            self.assertLessEqual(
                triton_choice_count,
                1,
                f"Config restriction stopped applying: got {triton_choice_count} "
                f"Triton choices for config {pinned}, expected at most 1",
            )

            if triton_compilation_fails:
                self.assertTrue(
                    exceeds,
                    lambda msg: f"{msg}\nConfig {pinned} failed to compile due to shared memory, "
                    "but the checker predicted it would NOT exceed shared memory limits.",
                )
            else:
                self.assertTrue(
                    captured_smem <= smem_estimation,
                    lambda msg: f"{msg}\nEstimated maximum smem should exceed actual smem used for config {pinned}",
                )

    def test_scaled_mm_block_k_pruning_excludes_rdna(self):
        import torch._inductor.heuristics.template.triton as triton_heuristics
        from torch._inductor.heuristics.template.triton import (
            ROCmScaledMMTemplateConfigHeuristic,
        )

        expected = {
            "gfx1100": [32, 64, 128],
            "gfx1151": [32, 64, 128],
            "gfx1200": [32, 64, 128],
            "gfx950": [128],
            "gfx1250": [128],
            "gfx1250-strict": [128],
        }
        heuristic = ROCmScaledMMTemplateConfigHeuristic()
        for arch, expected_block_k in expected.items():
            configs = [
                GemmConfig(64, 64, 32, 1, 4),
                GemmConfig(64, 64, 64, 1, 4),
                GemmConfig(64, 64, 128, 1, 4),
            ]
            with (
                self.subTest(arch=arch),
                mock.patch.object(
                    triton_heuristics, "rocm_gfx_arch", return_value=arch
                ),
            ):
                kept = [config.block_k for config in heuristic._filter_configs(configs)]
                self.assertEqual(kept, expected_block_k)


class TestMaxAutotunePrecompile(TestCase):
    def test_precompilation_threads(self):
        import threading
        from typing import Any
        from unittest.mock import Mock

        class FakeChoiceCaller(ChoiceCaller):
            def __init__(self) -> None:
                super().__init__("none", [], Mock(), description="")
                self.thread_id = None

            def precompile(self):
                self.thread_id = threading.get_ident()

            def call_name(self) -> str:
                return None

            def to_callable(self):
                return None

            def hash_key(self) -> str:
                return str(hash(self))

            def output_node(self) -> "TensorBox":  # noqa: F821
                return None

        fake_choices = [FakeChoiceCaller() for i in range(10)]
        fake_lookup_result = dict.fromkeys(fake_choices, 0.123)

        def no_lookup(
            choices: list[ChoiceCaller],
            op: str,
            inputs: str,
            benchmark: Callable[[Any], dict[ChoiceCaller, float]],
            hint_override: int | None = None,
        ) -> dict[ChoiceCaller, float] | None:
            if benchmark is not None:
                return benchmark(choices)

        asc = AlgorithmSelectorCache()

        def fake_benchmark_fn(*args, **kwargs):
            return fake_lookup_result

        main_thread_id = threading.get_ident()
        mock_debug_handler = Mock()
        old_debug_handler = V.debug
        try:
            V.set_debug_handler(mock_debug_handler)
            with patch.object(asc, "lookup", new=no_lookup):
                with patch.object(
                    asc, "make_benchmark_fn", return_value=fake_benchmark_fn
                ):
                    with config.patch(
                        {
                            "autotune_in_subproc": False,
                            "compile_threads": len(fake_choices),
                        }
                    ):
                        asc("test_call", fake_choices, [], Mock())
            for fake_choice in fake_choices:
                if fake_choice.thread_id is None:
                    raise AssertionError(
                        "Expected all ChoiceCaller's precompile method to have been called"
                    )
                if fake_choice.thread_id == main_thread_id:
                    raise AssertionError(
                        "Expected all ChoiceCaller's precompile method to have been called on separate thread"
                    )
        finally:
            V.set_debug_handler(old_debug_handler)

    def test_filled_cache_precompile(self):
        def fn(a, b, c):
            a = (a @ b) @ c
            a, b, c = (t.to(torch.float16) for t in [a, b, c])
            return (a @ b) @ c

        fn_c = torch.compile(mode="max-autotune-no-cudagraphs")(fn)
        inputs = [torch.rand([256, 256], device=GPU_TYPE) for _ in range(3)]
        from torch._dynamo.utils import counters

        self.assertEqual(fn(*inputs), fn_c(*inputs), atol=1e-2, rtol=1e-2)

        torch._dynamo.reset()
        counters.clear()

        fn_c = torch.compile(mode="max-autotune-no-cudagraphs")(fn)
        self.assertEqual(counters["inductor"]["select_algorithm_precompile"], 0)

    @config.patch(autotune_local_cache=False, autotune_remote_cache=False)
    @unittest.skipIf(config.triton.native_matmul, "native matmul has counter 0")
    def test_precompilations(self):
        def fn(a, b, c):
            a = (a @ b) @ c
            a, b, c = (t.to(torch.float16) for t in [a, b, c])
            return (a @ b) @ c

        fn_c = torch.compile(mode="max-autotune-no-cudagraphs")(fn)
        # Scale down so float16 doesn't overflow: rand [0,1) -> (a@b)@c has elements in [0, 256^2).
        # float16 max ~65504, so we keep values in a safe range (e.g. scale by 1/256).
        inputs = [torch.rand([256, 256], device=GPU_TYPE) / 256.0 for _ in range(3)]

        torch.testing.assert_close(fn_c(*inputs), fn(*inputs), atol=1e-2, rtol=1e-2)

        from torch._dynamo.utils import counters

        self.assertEqual(counters["inductor"]["select_algorithm_precompile"], 2)


@instantiate_parametrized_tests
class TestMaxAutotuneSubproc(TestCase):
    def _create_buffer(self, name, shape):
        return Buffer(
            name=name,
            layout=FixedLayout(
                torch.device(f"{GPU_TYPE}:0"), dtype=torch.float32, size=shape
            ),
        )

    def test_async_autotuner_skips_unscheduled_choices(self):
        inputs_key = "inputs"
        scheduled_choice = mock.Mock(hash_key=lambda: "scheduled")
        unscheduled_choice = mock.Mock(hash_key=lambda: "unscheduled")
        future = mock.Mock()
        future.result.return_value = 1.0
        with mock.patch.object(
            AsyncAutotuner,
            "choice_hash_to_future",
            {"scheduled" + inputs_key: future},
        ):
            self.assertEqual(
                {scheduled_choice: 1.0},
                AsyncAutotuner.get_results(
                    [scheduled_choice, unscheduled_choice], inputs_key
                ),
            )

    def test_async_autotuner_does_not_reuse_future_across_modules(self):
        """A Future belongs to the generated module it was scheduled for.

        choice_hash_to_future is process-global and never invalidated. Keyed on
        hash_key() + inputs_key alone, two compilations that share shapes and config
        collide, so start() sees the key already present and skips submitting, and
        get_results() hands back the earlier compilation's Future. If that one
        aborted -- or its cache dir has since been deleted -- the subprocess cannot
        load the module, returns inf, and every choice looks unbenchmarkable.

        Including the module path in the key keeps a Future scoped to its own module.
        """
        inputs_key = "inputs"

        def choice_for(module_path):
            # Same hash_key on purpose: identical shapes and config, different
            # generated module -- the case the bare key cannot tell apart.
            choice = mock.Mock(hash_key=lambda: "same")
            choice.bmreq.module_path = module_path
            return choice

        stale = choice_for("/tmp/torchinductor_old/aa/kernel.py")
        fresh = choice_for("/tmp/torchinductor_new/bb/kernel.py")

        self.assertNotEqual(
            AsyncAutotuner.get_choice_hash(stale, inputs_key),
            AsyncAutotuner.get_choice_hash(fresh, inputs_key),
        )

        # A Future left over for the stale module must not be served to the fresh one.
        stale_future = mock.Mock()
        stale_future.result.return_value = float("inf")
        with mock.patch.object(
            AsyncAutotuner,
            "choice_hash_to_future",
            {AsyncAutotuner.get_choice_hash(stale, inputs_key): stale_future},
        ):
            self.assertEqual({}, AsyncAutotuner.get_results([fresh], inputs_key))

    @skipIfXpu(msg="XPU not support multiprocessing tensor reduction")
    def test_benchmark_choice_in_subproc(self):
        gm = make_fx(
            lambda: torch.zeros(2, 3)
        )()  # a dummy graph to construct the GraphLowering
        graph = GraphLowering(gm)

        # the graph handler is needed to create benchmark example value below
        with V.set_graph_handler(graph):
            buf1 = self._create_buffer("mat1", (2, 3))
            buf2 = self._create_buffer("mat2", (3, 2))
            buf3 = self._create_buffer("mat3", (2, 3))
            buf4 = self._create_buffer("mat4", (3, 2))

            layout = FixedLayout(torch.device(f"{GPU_TYPE}:0"), torch.float32, (2, 2))

            mat1 = AlgorithmSelectorCache.benchmark_example_value(buf1)
            mat2 = AlgorithmSelectorCache.benchmark_example_value(buf2)
            mat3 = AlgorithmSelectorCache.benchmark_example_value(buf3)
            mat4 = AlgorithmSelectorCache.benchmark_example_value(buf4)

            out = AlgorithmSelectorCache.benchmark_example_value(layout)
            # expected_out = (mat1 @ mat2) + (mat3 @ mat4)
            expected_out = None

            choice = aten_mm_plus_mm.bind((buf1, buf2, buf3, buf4), layout)
            # use a tensor since the mutation to a python list in a sub process
            # is not synced back to the parent process
            timings = torch.zeros(3, dtype=torch.float32)
            ctx = mp.get_context("spawn")
            child = ctx.Process(
                target=benchmark_choice,
                args=(choice, (mat1, mat2, mat3, mat4), out, expected_out, timings),
            )
            child.start()
            child.join()
            self.assertEqual(0, child.exitcode)
            print(f"timings is {timings}, out {out}, expected_out {expected_out}")

    @skipIfXpu(msg="XPU not support multiprocessing tensor reduction")
    def test_benchmark_choice_fail_in_subproc(self):
        gm = make_fx(
            lambda: torch.zeros(2, 3)
        )()  # a dummy graph to construct the GraphLowering
        graph = GraphLowering(gm)

        # the graph handler is needed to create benchmark example value below
        with V.set_graph_handler(graph):
            buf1 = self._create_buffer("mat1", (2, 3))
            buf2 = self._create_buffer("mat2", (3, 2))
            buf3 = self._create_buffer("mat3", (2, 3))
            buf4 = self._create_buffer("mat4", (3, 2))

            layout = FixedLayout(torch.device(f"{GPU_TYPE}:0"), torch.float32, (2, 2))

            mat1 = AlgorithmSelectorCache.benchmark_example_value(buf1)
            mat2 = AlgorithmSelectorCache.benchmark_example_value(buf2)
            mat3 = AlgorithmSelectorCache.benchmark_example_value(buf3)
            mat4 = AlgorithmSelectorCache.benchmark_example_value(buf4)

            out = AlgorithmSelectorCache.benchmark_example_value(layout)
            expected_out = (mat1 @ mat2) + (mat3 @ mat4)

            choice = FailChoiceCaller("fail_choice_caller", [], None, description="")

            # use a tensor since python list is not synced back
            timings = torch.zeros(3, dtype=torch.float32)
            ctx = mp.get_context("spawn")
            child = ctx.Process(
                target=benchmark_choice,
                args=(choice, (mat1, mat2, mat3, mat4), out, expected_out, timings),
            )
            child.start()
            child.join()
            self.assertNotEqual(0, child.exitcode)

    @parametrize("autotune_in_subproc", (True, False))
    @parametrize("autotune_multi_device", (True, False))
    def test_max_autotune_mm_plus_mm(self, autotune_in_subproc, autotune_multi_device):
        """
        This crash previously due to a triton issue: https://github.com/triton-lang/triton/issues/1298 .
        With autotuning in subprocess, we don't crash anymore.
        """
        m, n, k = 2048, 1536, 64

        def mm_plus_mm(a, b, c, d):
            return a @ b + c @ d

        a = torch.randn(m, k).to(GPU_TYPE)
        b = torch.randn(k, n).to(GPU_TYPE)
        c = torch.randn(m, k).to(GPU_TYPE)
        d = torch.randn(k, n).to(GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": autotune_in_subproc,
                "autotune_multi_device": autotune_multi_device,
            }
        ):
            torch.compile(mm_plus_mm)(a, b, c, d)

    @parametrize("dynamic", (False, True))
    def test_max_autotune_regular_mm(self, dynamic: bool):
        """
        Make sure autotuning mm in sub processes work without crashes.
        """

        def mm(a, b):
            a = torch.sin(a)
            return a @ b

        a = torch.randn(100, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)

        with config.patch({"max_autotune": True, "autotune_in_subproc": True}):
            torch.compile(mm, dynamic=dynamic)(a, b)

    def test_max_autotune_profiler_benchmarker_smoke(self):
        """
        Smoke test that a simple max-autotune matmul runs with profiler
        benchmarker selection enabled through config patching, and records
        positive autotune benchmark timing.
        """

        def mm(a, b):
            return a @ b

        a = torch.randn(64, 32).to(GPU_TYPE)
        b = torch.randn(32, 64).to(GPU_TYPE)

        import torch._inductor.runtime.benchmarking as inductor_benchmarking

        benchmark_timings_ms = []
        original_benchmark_gpu = inductor_benchmarking.benchmarker.benchmark_gpu

        def benchmark_gpu_with_capture(*args, **kwargs):
            timing_ms = original_benchmark_gpu(*args, **kwargs)
            benchmark_timings_ms.append(timing_ms)
            return timing_ms

        with config.patch(
            {"max_autotune": True, "use_torch_profiler_benchmarker": True}
        ):
            with mock.patch.object(
                inductor_benchmarking.benchmarker,
                "benchmark_gpu",
                side_effect=benchmark_gpu_with_capture,
            ):
                torch.compile(mm)(a, b)

        finite_timings_ms = [t for t in benchmark_timings_ms if math.isfinite(t)]
        self.assertGreater(
            len(finite_timings_ms),
            0,
            lambda msg: f"{msg}\nExpected finite autotune benchmark timings, got {benchmark_timings_ms}",
        )
        self.assertGreater(
            min(finite_timings_ms),
            0.0,
            lambda msg: f"{msg}\nExpected autotune benchmark timing > 0, got {finite_timings_ms}",
        )

    @parametrize("search_space", ("DEFAULT", "EXHAUSTIVE"))
    @parametrize("dynamic", (False, True))
    def test_max_autotune_addmm(self, search_space, dynamic=False):
        """
        Make sure autotuning addmm in sub processes work without crashes.
        """

        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        def addmm(x, a, b):
            return torch.addmm(x, a, b)

        x = torch.randn(100).to(GPU_TYPE)
        a = torch.randn(100, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)
        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_search_space": search_space,
            }
        ):
            Y_compiled = torch.compile(addmm, dynamic=dynamic)(x, a, b)
            Y = addmm(x, a, b)
            torch.testing.assert_close(Y_compiled, Y, atol=1e-2, rtol=1e-2)

    def test_triton_template_with_epilogues_and_dynamic_shape(self):
        def fn(
            x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, mul: torch.Tensor
        ) -> torch.Tensor:
            return (
                torch.nn.functional.relu(
                    torch.matmul(torch.transpose(x, 0, 1), torch.transpose(w, 0, 1))
                    + bias
                )
                * mul
            )

        M0 = 5
        M1 = 8
        K = 4
        N = 3
        w = torch.rand(N, K).to(GPU_TYPE).half()
        b = torch.rand(N).to(GPU_TYPE).half()

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "Triton",
            }
        ):
            compiled_fn = torch.compile(
                fn, fullgraph=True, dynamic=True, mode="max-autotune-no-cudagraphs"
            )

            x0 = torch.rand(K, M0).to(GPU_TYPE).half()
            mul0 = torch.rand(M0, N).to(GPU_TYPE).half()
            y0 = compiled_fn(x0, w, b, mul0)
            y0_expected = fn(x0, w, b, mul0)
            torch.testing.assert_close(y0, y0_expected)

            x1 = torch.rand(K, M1).to(GPU_TYPE).half()
            mul1 = torch.rand(M1, N).to(GPU_TYPE).half()
            y1 = compiled_fn(x1, w, b, mul1)
            y1_expected = fn(x1, w, b, mul1)
            torch.testing.assert_close(y1, y1_expected)


@instantiate_parametrized_tests
class TestMaxAutotuneRemoteCache(TestCase):
    def setUp(self):
        super().setUp()
        PatchCaches.setUp()

    def tearDown(self):
        super().tearDown()
        PatchCaches.tearDown()

    @parametrize("dynamic", (False, True))
    @config.patch(
        {"compile_threads": 1, "prologue_fusion": False}
    )  # Worker processes do not register PatchCaches() properly
    def test_max_autotune_remote_caching(self, dynamic: bool):
        def mm(a, b):
            a = torch.sin(a)
            return a @ b

        a = torch.randn(100, 10).to(GPU_TYPE)
        b = torch.randn(10, 100).to(GPU_TYPE)

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        def f(x, y):
            return Model()(x, y)

        x = torch.randn(100, 100).to(GPU_TYPE)
        y = torch.randn(100, 100).to(GPU_TYPE)

        with (
            config.patch(
                {
                    "autotune_local_cache": False,
                    "autotune_remote_cache": True,
                }
            ),
            patch.dict(os.environ),
            PatchCaches(),
        ):
            os.environ.pop("TRITON_CACHE_MANAGER", None)
            with config.patch({"max_autotune": True}):
                for _ in range(4):
                    with fresh_cache():
                        torch.compile(mm, dynamic=dynamic)(a, b)
                    reset()
                with (
                    torch.compiler.config.patch({"cache_key_tag": "test"}),
                    fresh_cache(),
                ):
                    torch.compile(mm, dynamic=dynamic)(a, b)
                    reset()

                global_stats.report()
                self.assertEqual(global_stats.autotune_remote, Stats(2, 3, 2))

            global_stats.reset()
            for _ in range(4):
                with fresh_cache():
                    torch.compile(f, dynamic=dynamic)(x, y)
                reset()
            with torch.compiler.config.patch({"cache_key_tag": "test"}), fresh_cache():
                torch.compile(mm, dynamic=dynamic)(a, b)
                reset()
            global_stats.report()
            self.assertEqual(global_stats.autotune_remote, Stats(2, 3, 2))


class _TestTritonTemplateCaller(TritonTemplateCaller):
    def __init__(self, bmreq: _TestBenchmarkRequest):
        self.bmreq = bmreq

    def __str__(self) -> str:
        return "test"


class TestTuningProcess(TestCase):
    def check_healthy(self, p: TuningProcess, device: int | str | None = None):
        result = random.random()
        bmreq = _TestBenchmarkRequest(result, device=device)
        p.put(bmreq.benchmark)
        self.assertEqual(p.get(), result)

    def test_tuning_subproc_timeout(self):
        p = TuningProcess(None)

        bmreq = _TestBenchmarkRequest(0, sleep=120)
        p.put(bmreq.benchmark)
        with self.assertRaises(TimeoutError):
            p.get(timeout=1.0)

        # Make sure the TuningProcess is still usable after a timeout.
        self.check_healthy(p)
        p.shutdown()

    def test_tuning_subproc_exception(self):
        p = TuningProcess(None)

        bmreq = _TestBenchmarkRequest(0, exc=RuntimeError("Fail"))
        p.put(bmreq.benchmark)
        with self.assertRaises(RuntimeError):
            p.get()

        # Make sure the TuningProcess is still usable after an exception.
        self.check_healthy(p)
        p.shutdown()

    def test_tuning_subproc_crash(self):
        p = TuningProcess(None)

        bmreq = _TestBenchmarkRequest(0, crash=True)
        p.put(bmreq.benchmark)
        with self.assertRaises(EOFError):
            p.get()

        # Make sure the TuningProcess is still usable after a crash.
        self.check_healthy(p)
        p.shutdown()

    def test_tuning_subproc_killed(self):
        p = TuningProcess(None)
        p.kill()
        self.check_healthy(p)
        p.shutdown()

    def test_visible_devices(self):
        device_list = TuningProcessPool.get_device_list()
        for device in device_list:
            p = TuningProcess(device)
            self.check_healthy(p, device=device)
            p.shutdown()

    def test_rocm_subprocess_sees_its_device_through_hip_visible_devices(self):
        # HIP reads CUDA_VISIBLE_DEVICES only when HIP_VISIBLE_DEVICES is unset.
        parent_env = {
            "HIP_VISIBLE_DEVICES": "4,5,6,7",
            "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        }
        with (
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.dict(os.environ, parent_env),
        ):
            p = TuningProcess(5)
        try:
            for env_var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                p.put(_TestEnvBenchmarkRequest(env_var).benchmark)
                self.assertEqual(p.get(), "5")
        finally:
            p.shutdown()

    def test_cuda_subprocess_leaves_hip_visible_devices_alone(self):
        with (
            mock.patch.object(torch.version, "hip", None),
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "4,5"}),
        ):
            p = TuningProcess(1)
        try:
            p.put(_TestEnvBenchmarkRequest("HIP_VISIBLE_DEVICES").benchmark)
            self.assertEqual(p.get(), "4,5")
            p.put(_TestEnvBenchmarkRequest("CUDA_VISIBLE_DEVICES").benchmark)
            self.assertEqual(p.get(), "1")
        finally:
            p.shutdown()

    def test_rocm_subprocess_inherits_rocr_visible_devices(self):
        # HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES index the devices it leaves.
        with (
            mock.patch.object(torch.version, "hip", "7.0"),
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "2,3"}),
        ):
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            p = TuningProcess(1)
        try:
            for env_var, expected in (
                ("ROCR_VISIBLE_DEVICES", "2,3"),
                ("HIP_VISIBLE_DEVICES", "1"),
                ("CUDA_VISIBLE_DEVICES", "1"),
            ):
                with self.subTest(env_var=env_var):
                    p.put(_TestEnvBenchmarkRequest(env_var).benchmark)
                    self.assertEqual(p.get(), expected)
        finally:
            p.shutdown()

    @config.patch({"autotune_multi_device": True})
    def test_subprocess_with_uuid_visible_devices_gets_one_uuid(self):
        uuids = ["GPU-1a2b", "GPU-3c4d"]
        for hip, env_var in (
            (None, "CUDA_VISIBLE_DEVICES"),
            ("7.0", "HIP_VISIBLE_DEVICES"),
        ):
            with self.subTest(env_var=env_var):
                with (
                    mock.patch(
                        "torch._inductor.autotune_process.get_interface_for_device"
                    ) as get_interface_mock,
                    mock.patch(
                        "torch._inductor.autotune_process.get_gpu_type",
                        return_value="cuda",
                    ),
                    mock.patch.object(torch.version, "hip", hip),
                    mock.patch.dict(os.environ, {env_var: ",".join(uuids)}),
                ):
                    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
                    if hip is None:
                        os.environ.pop("HIP_VISIBLE_DEVICES", None)
                    get_interface_mock.return_value.device_count.return_value = 2
                    devices = TuningProcessPool.get_device_list()
                    procs = [TuningProcess(device) for device in devices]
                try:
                    for p, expected_uuid in zip(procs, uuids):
                        p.put(_TestEnvBenchmarkRequest(env_var).benchmark)
                        self.assertEqual(p.get(), expected_uuid)
                    self.assertEqual(devices, uuids)
                finally:
                    for p in procs:
                        p.shutdown()

    @unittest.skipIf(GPU_TYPE != "cuda", "CUDA/ROCm UUID test")
    @config.patch({"autotune_multi_device": True})
    def test_subprocess_with_host_gpu_uuids_sees_one_device(self):
        raw_uuids = (
            torch.cuda._raw_device_uuid_amdsmi()
            if torch.version.hip
            else torch.cuda._raw_device_uuid_nvml()
        )
        if not raw_uuids:
            self.skipTest("NVML/amdsmi UUID discovery unavailable")
        count = torch.cuda.device_count()
        if count == 0 or len(raw_uuids) != count:
            self.skipTest("Visible devices already restricted by parent environment")
        uuids = [f"GPU-{u}" for u in raw_uuids] if torch.version.hip else raw_uuids
        env_var = "HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
        with mock.patch.dict(os.environ, {env_var: ",".join(uuids)}):
            if not torch.version.hip:
                os.environ.pop("HIP_VISIBLE_DEVICES", None)
            devices = TuningProcessPool.get_device_list()
            procs = [TuningProcess(device) for device in devices]
        try:
            for p in procs:
                # Ask the CUDA/HIP runtime: torch.cuda.device_count() in a child that
                # has not initialized CUDA only re-parses the env var through NVML/amdsmi.
                p.put(torch._C._cuda_getDeviceCount)
                self.assertEqual(p.get(), 1)
            self.assertEqual(devices, uuids)
        finally:
            for p in procs:
                p.shutdown()


class TestTuningProcessPool(TestCase):
    # Use only one device/subprocess so we test the process restarts
    # and is usable after a crash.
    def assert_path_in_dir(self, path, expected_dir):
        self.assertEqual(
            os.path.commonpath([path, expected_dir]),
            expected_dir,
        )

    @config.patch({"autotune_multi_device": False})
    def test_tuning_pool_cache_env_resets(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TRITON_CACHE_DIR", None)
            tuning_pool = TuningProcessPool()
            choice = _TestTritonTemplateCaller(
                _TestEnvBenchmarkRequest("TRITON_CACHE_DIR")
            )
            stale_triton_cache_dir = os.path.join(
                tempfile.gettempdir(), "stale_triton_cache"
            )

            try:
                process = tuning_pool.processes[0]
                process.put(
                    choice.bmreq.benchmark,
                    extra_env={"TRITON_CACHE_DIR": stale_triton_cache_dir},
                )
                self.assertEqual(process.get(), stale_triton_cache_dir)

                self.assertIsNone(os.environ.get("TRITON_CACHE_DIR"))
                self.assertIsNone(tuning_pool.target(choice))
            finally:
                tuning_pool.shutdown()

    @config.patch({"autotune_multi_device": False})
    def test_tuning_pool_cache_env_clears_codecache(self):
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            tempfile.TemporaryDirectory() as cache_dir_1,
            tempfile.TemporaryDirectory() as cache_dir_2,
        ):
            tuning_pool = TuningProcessPool()
            choice = _TestTritonTemplateCaller(_TestCodeCacheBenchmarkRequest())

            try:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir_1
                path_1 = tuning_pool.target(choice)
                self.assert_path_in_dir(path_1, cache_dir_1)

                os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir_2
                path_2 = tuning_pool.target(choice)
                self.assert_path_in_dir(path_2, cache_dir_2)
                self.assertNotEqual(path_1, path_2)
            finally:
                tuning_pool.shutdown()

    @config.patch({"pipeline_max_autotune_gemm": True})
    def test_autotune_process_pool_cache_env_resets(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TRITON_CACHE_DIR", None)
            autotune_pool = AutotuneProcessPool()
            bmreq = _TestEnvBenchmarkRequest("TRITON_CACHE_DIR")
            stale_triton_cache_dir = os.path.join(
                tempfile.gettempdir(), "stale_triton_cache"
            )

            try:
                os.environ["TRITON_CACHE_DIR"] = stale_triton_cache_dir
                self.assertEqual(
                    autotune_pool.submit(
                        run_autotune_in_subprocess,
                        bmreq,
                    ).result(timeout=30),
                    stale_triton_cache_dir,
                )

                os.environ.pop("TRITON_CACHE_DIR", None)
                self.assertIsNone(
                    autotune_pool.submit(
                        run_autotune_in_subprocess,
                        bmreq,
                    ).result(timeout=30)
                )
            finally:
                autotune_pool._shutdown()

    @config.patch({"pipeline_max_autotune_gemm": True})
    def test_autotune_process_pool_cache_env_clears_codecache(self):
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            tempfile.TemporaryDirectory() as cache_dir_1,
            tempfile.TemporaryDirectory() as cache_dir_2,
        ):
            autotune_pool = AutotuneProcessPool()
            bmreq = _TestCodeCacheBenchmarkRequest()

            try:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir_1
                path_1 = autotune_pool.submit(
                    run_autotune_in_subprocess,
                    bmreq,
                ).result(timeout=30)
                self.assert_path_in_dir(path_1, cache_dir_1)

                os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir_2
                path_2 = autotune_pool.submit(
                    run_autotune_in_subprocess,
                    bmreq,
                ).result(timeout=30)
                self.assert_path_in_dir(path_2, cache_dir_2)
                self.assertNotEqual(path_1, path_2)
            finally:
                autotune_pool._shutdown()

    @config.patch({"autotune_multi_device": False})
    def test_tuning_pool_crash(self):
        tuning_pool = TuningProcessPool()

        # First force the tuning process to crash.
        bmreq = _TestBenchmarkRequest(0, crash=True)
        choice = _TestTritonTemplateCaller(bmreq)

        timings = tuning_pool.benchmark([choice])
        self.assertTrue(choice in timings)
        self.assertEqual(timings[choice], float("inf"))

        # Then send another request and make sure the sub-process
        # has restarted and is operational.
        bmreq = _TestBenchmarkRequest(3.14)
        choice = _TestTritonTemplateCaller(bmreq)

        timings = tuning_pool.benchmark([choice])
        self.assertTrue(choice in timings)
        self.assertEqual(timings[choice], bmreq.result)

        tuning_pool.shutdown()

    @config.patch({"autotune_multi_device": False})
    def test_tuning_pool_timeout(self):
        tuning_pool = TuningProcessPool()

        # First force the tuning process to timeout.
        bmreq = _TestBenchmarkRequest(0, sleep=120)
        choice = _TestTritonTemplateCaller(bmreq)

        with config.patch({"max_autotune_subproc_result_timeout_seconds": 1.0}):
            timings = tuning_pool.benchmark([choice])
        self.assertTrue(choice in timings)
        self.assertEqual(timings[choice], float("inf"))

        # Then send another request and make sure the sub-process
        # has restarted and is operational.
        bmreq = _TestBenchmarkRequest(3.14)
        choice = _TestTritonTemplateCaller(bmreq)

        timings = tuning_pool.benchmark([choice])
        self.assertTrue(choice in timings)
        self.assertEqual(timings[choice], bmreq.result)

        tuning_pool.shutdown()

    @config.patch({"autotune_multi_device": True})
    def test_tuning_pool_multiple_devices(self):
        # Adapt the test to the available devices (and whether the backend-specific
        # visible devices env var
        # is already set in the environment); use a subset of the available devices
        # to ensure only the subset are visible to the sub-processes.
        # Narrow the variable get_device_list reads first (HIP_VISIBLE_DEVICES on ROCm).
        env_vars = _visible_devices_env_vars(GPU_TYPE)
        visible_devices_env_var = next(
            (v for v in env_vars if os.environ.get(v)), env_vars[0]
        )
        if os.environ.get(visible_devices_env_var):
            visible_devices = os.environ[visible_devices_env_var].split(",")
        else:
            device_interface = get_interface_for_device(GPU_TYPE)
            visible_devices = [str(d) for d in range(device_interface.device_count())]

        selected_visible_devices = ",".join(visible_devices[-2:])
        with unittest.mock.patch.dict(
            os.environ, {visible_devices_env_var: selected_visible_devices}
        ):
            tuning_pool = TuningProcessPool()

        choice1 = _TestTritonTemplateCaller(_TestBenchmarkRequest(3.14))
        choice2 = _TestTritonTemplateCaller(_TestBenchmarkRequest(2.718))

        timings = tuning_pool.benchmark([choice1, choice2])
        self.assertEqual(timings[choice1], choice1.bmreq.result)
        self.assertEqual(timings[choice2], choice2.bmreq.result)

        tuning_pool.shutdown()

    def test_get_visible_devices_env_var(self):
        self.assertEqual(get_visible_devices_env_var("cuda"), "CUDA_VISIBLE_DEVICES")
        self.assertEqual(get_visible_devices_env_var("xpu"), "ZE_AFFINITY_MASK")

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_with_affinity_mask(self):
        env_var = get_visible_devices_env_var(GPU_TYPE)
        env_value = "1,3"

        with (
            mock.patch(
                "torch._inductor.autotune_process.get_interface_for_device"
            ) as get_interface_mock,
            unittest.mock.patch.dict(os.environ, {env_var: env_value}, clear=False),
        ):
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            get_interface_mock.return_value.device_count.return_value = 4
            self.assertEqual(TuningProcessPool.get_device_list(), [1, 3])

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_prefers_hip_visible_devices_on_rocm(self):
        env = {"HIP_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
        with (
            mock.patch(
                "torch._inductor.autotune_process.get_interface_for_device"
            ) as get_interface_mock,
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.object(torch.version, "hip", "7.0"),
            unittest.mock.patch.dict(os.environ, env, clear=False),
        ):
            get_interface_mock.return_value.device_count.return_value = 2
            self.assertEqual(TuningProcessPool.get_device_list(), [2, 3])

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_skips_empty_hip_visible_devices_on_rocm(self):
        env = {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "0,1"}
        with (
            mock.patch(
                "torch._inductor.autotune_process.get_interface_for_device"
            ) as get_interface_mock,
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.object(torch.version, "hip", "7.0"),
            unittest.mock.patch.dict(os.environ, env, clear=False),
        ):
            get_interface_mock.return_value.device_count.return_value = 2
            self.assertEqual(TuningProcessPool.get_device_list(), [0, 1])

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_with_only_rocr_visible_devices(self):
        with (
            mock.patch(
                "torch._inductor.autotune_process.get_interface_for_device"
            ) as get_interface_mock,
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.object(torch.version, "hip", "7.0"),
            unittest.mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "2,3"}),
        ):
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            get_interface_mock.return_value.device_count.return_value = 2
            self.assertEqual(TuningProcessPool.get_device_list(), [0, 1])

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_with_device_uuids(self):
        for hip, env_var, uuids in (
            ("7.0", "HIP_VISIBLE_DEVICES", ["GPU-1a2b", "GPU-3c4d"]),
            (None, "CUDA_VISIBLE_DEVICES", ["GPU-1a2b", "GPU-3c4d"]),
            # CUDA enumerates one MIG device per process.
            (None, "CUDA_VISIBLE_DEVICES", ["MIG-1a2b"]),
        ):
            with (
                self.subTest(env_var=env_var, uuids=uuids),
                mock.patch(
                    "torch._inductor.autotune_process.get_interface_for_device"
                ) as get_interface_mock,
                mock.patch(
                    "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
                ),
                mock.patch.object(torch.version, "hip", hip),
                unittest.mock.patch.dict(
                    os.environ, {env_var: ",".join(uuids)}, clear=False
                ),
            ):
                if hip is None:
                    os.environ.pop("HIP_VISIBLE_DEVICES", None)
                get_interface_mock.return_value.device_count.return_value = len(uuids)
                self.assertEqual(TuningProcessPool.get_device_list(), uuids)
                pool = TuningThreadPool()
                try:
                    self.assertEqual(pool.devices, list(range(len(uuids))))
                finally:
                    pool.shutdown()

    @config.patch({"autotune_multi_device": True})
    def test_get_device_list_rejects_invalid_visible_devices(self):
        for gpu_type, hip, env_var, value in (
            ("cuda", "7.0", "HIP_VISIBLE_DEVICES", "foo,bar"),
            ("cuda", "7.0", "HIP_VISIBLE_DEVICES", "GPU-1a2b,0"),
            ("cuda", "7.0", "HIP_VISIBLE_DEVICES", "MIG-1a2b"),
            ("cuda", None, "CUDA_VISIBLE_DEVICES", "GPU-"),
            # The driver stops at the first entry without the prefix.
            ("cuda", None, "CUDA_VISIBLE_DEVICES", "GPU-1a2b, GPU-3c4d"),
            ("xpu", None, "ZE_AFFINITY_MASK", "0.0,0.1"),
        ):
            with (
                self.subTest(env_var=env_var, value=value),
                mock.patch(
                    "torch._inductor.autotune_process.get_interface_for_device"
                ) as get_interface_mock,
                mock.patch(
                    "torch._inductor.autotune_process.get_gpu_type",
                    return_value=gpu_type,
                ),
                mock.patch.object(torch.version, "hip", hip),
                unittest.mock.patch.dict(os.environ, {env_var: value}, clear=False),
            ):
                get_interface_mock.return_value.device_count.return_value = 2
                with self.assertRaisesRegex(
                    ValueError, "does not list device indices or GPU UUIDs"
                ):
                    TuningProcessPool.get_device_list()

    @config.patch({"autotune_multi_device": True})
    def test_thread_pool_devices_are_ordinals_in_this_process(self):
        env = {"HIP_VISIBLE_DEVICES": "4,5"}
        with (
            mock.patch(
                "torch._inductor.autotune_process.get_interface_for_device"
            ) as get_interface_mock,
            mock.patch(
                "torch._inductor.autotune_process.get_gpu_type", return_value="cuda"
            ),
            mock.patch.object(torch.version, "hip", "7.0"),
            unittest.mock.patch.dict(os.environ, env, clear=False),
        ):
            get_interface_mock.return_value.device_count.return_value = 2
            self.assertEqual(TuningProcessPool.get_device_list(), [4, 5])
            pool = TuningThreadPool()
            try:
                self.assertEqual(pool.devices, [0, 1])
            finally:
                pool.shutdown()

    @config.patch({"autotune_multi_device": True})
    def test_thread_pool_ignores_visible_devices_values(self):
        for gpu_type, hip, env in (
            ("xpu", None, {"ZE_AFFINITY_MASK": "0.0,0.1"}),
            ("cuda", "7.0", {"HIP_VISIBLE_DEVICES": "GPU-1a2b,GPU-3c4d"}),
        ):
            with (
                self.subTest(env=env),
                mock.patch(
                    "torch._inductor.autotune_process.get_interface_for_device"
                ) as get_interface_mock,
                mock.patch(
                    "torch._inductor.autotune_process.get_gpu_type",
                    return_value=gpu_type,
                ),
                mock.patch.object(torch.version, "hip", hip),
                unittest.mock.patch.dict(os.environ, env, clear=False),
            ):
                get_interface_mock.return_value.device_count.return_value = 2
                pool = TuningThreadPool()
                try:
                    self.assertEqual(pool.devices, [0, 1])
                finally:
                    pool.shutdown()

    def test_add_feedback_saver(self):
        """Test that add_feedback_saver correctly adds feedback functions."""
        from torch._inductor.select_algorithm import get_algorithm_selector_cache

        # Clear any existing feedback savers
        clear_feedback_savers()

        # Create a simple feedback saver function
        feedback_calls = []

        def simple_feedback_saver(
            timings, name, input_nodes, choices, profiled_time, precompile_times
        ):
            feedback_calls.append(
                {
                    "name": name,
                    "num_choices": len(choices),
                    "num_timings": len(timings),
                    "has_profiled_time": profiled_time is not None,
                }
            )

        # Add the feedback saver
        add_feedback_saver(simple_feedback_saver)

        # Get the global cache and verify the function was added
        cache = get_algorithm_selector_cache()
        self.assertEqual(len(cache.feedback_saver_fns), 1)
        self.assertEqual(cache.feedback_saver_fns[0], simple_feedback_saver)

        # Test that we can add multiple feedback savers
        def another_feedback_saver(
            timings, name, input_nodes, choices, profiled_time, precompile_times
        ):
            pass

        add_feedback_saver(another_feedback_saver)
        self.assertEqual(len(cache.feedback_saver_fns), 2)

        # Clean up
        clear_feedback_savers()

    def test_clear_feedback_savers(self):
        """Test that clear_feedback_savers removes all feedback functions."""
        from torch._inductor.select_algorithm import get_algorithm_selector_cache

        # Add some feedback savers first
        def feedback_saver1(
            timings, name, input_nodes, choices, profiled_time, precompile_times
        ):
            pass

        def feedback_saver2(
            timings, name, input_nodes, choices, profiled_time, precompile_times
        ):
            pass

        add_feedback_saver(feedback_saver1)
        add_feedback_saver(feedback_saver2)

        # Verify they were added
        cache = get_algorithm_selector_cache()
        self.assertEqual(len(cache.feedback_saver_fns), 2)

        # Clear all feedback savers
        clear_feedback_savers()

        # Verify they were cleared
        self.assertEqual(len(cache.feedback_saver_fns), 0)

    def test_feedback_saver_integration(self):
        """Test that feedback savers are actually called during autotuning."""
        # Clear any existing feedback savers
        clear_feedback_savers()

        feedback_calls = []

        def test_feedback_saver(
            timings, name, input_nodes, choices, profiled_time, precompile_times
        ):
            # Store information about the call for verification
            feedback_calls.append(
                {
                    "name": name,
                    "num_choices": len(choices),
                    "num_timings": len(timings),
                    "input_node_count": len(input_nodes),
                }
            )

        # Add our test feedback saver
        add_feedback_saver(test_feedback_saver)

        # Create a simple matrix multiplication that will trigger autotuning
        def mm(a, b):
            return a @ b

        a = torch.randn(32, 32, device=GPU_TYPE)
        b = torch.randn(32, 32, device=GPU_TYPE)

        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.native_matmul": False,
            }
        ):
            torch.compile(mm)(a, b)

        # Verify that our feedback saver was called
        self.assertGreater(
            len(feedback_calls), 0, "Feedback saver should have been called"
        )

        # Verify the structure of the feedback call
        call = feedback_calls[0]
        self.assertIn("name", call)
        self.assertIn("num_choices", call)
        self.assertIn("num_timings", call)
        self.assertIn("input_node_count", call)
        self.assertGreater(call["num_choices"], 0)
        self.assertEqual(call["input_node_count"], 2)  # Two input matrices

        # Clean up
        clear_feedback_savers()


@instantiate_parametrized_tests
class TestPrologueFusion(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "max_autotune": True,
                    "prologue_fusion": True,
                    "benchmark_template_fusion": False,
                    "shape_padding": False,
                    "max_autotune_gemm_backends": "TRITON",
                    "test_configs.max_mm_configs": 4,  # significantly speeds up tests
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    def check_code(self, code_str, num_kernels, num_allocs, num_deallocs):
        FileCheck().check(get_func_call()).check_count(
            get_kernel_launch(),
            num_kernels,
            exactly=True,
        ).run(code_str)

        if num_allocs is not None:
            FileCheck().check(get_func_call()).check_count(
                "empty_strided", num_allocs, exactly=True
            ).run(code_str)

        # skip the deallocation check when using cpp_wrapper; most deallocations happen
        # outside of our control via RAIIAtenTensorHandle
        if num_deallocs is not None and not config.cpp_wrapper:
            FileCheck().check(get_func_call()).check_count(
                "del", num_deallocs, exactly=True
            ).run(code_str)

    @contextlib.contextmanager
    def force_template_fusion_benchmark(self):
        with (
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
        ):
            yield

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_shared_prefix_and_input_prologue_fusion(self):
        M = K = N = 64

        def foo(x, b):
            computed = x * 2.0
            return torch.addmm(computed, computed, b)

        x = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)

        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(foo), x, b)

        self.assertEqual(out, foo(x, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    @parametrize("sizes", ((64, 128, 256), (128, 128, 128), (63, 120, 250)))
    def test_upcast(self, sizes):
        M, K, N = sizes

        x = torch.rand([M, K], dtype=torch.float16, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)

        def foo(x, y):
            return x.to(y.dtype) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)
        if config.triton.native_matmul:
            # native matmul preserves zero mask - need to optimize; see codegen/triton.py
            FileCheck().check("a =").check("tl.where").check("tl.dot").run(code[0])
        else:
            # upcast preserves zero mask
            FileCheck().check("a =").check_not("tl.where").check("tl.dot").run(code[0])

    @unittest.skip("Triton bug in compilation")
    def test_gather_fusion(self):
        M, K, N = (64, 128, 256)
        x = torch.rand([M, K], dtype=torch.float16, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float16, device=GPU_TYPE)

        index = torch.randperm(M, device=GPU_TYPE)

        def foo(x, y, index):
            return (x[index]) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y, index)
        self.assertEqual(out, foo(x, y, index), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=3)

        # should be done in low precision
        (
            FileCheck()
            .check("for k_idx")
            .check_not("to(tl.float32)")
            .check("dot")
            .run(code[0])
        )

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FP8,
        "FP8 is only supported on H100+, SM 8.9 and MI300+ devices",
    )
    @config.patch({"triton.native_matmul": False})
    def test_low_precision(self):
        M = K = N = 128

        x = torch.rand([M, K], device=GPU_TYPE).to(torch.float8_e4m3fn)
        y = torch.rand([K, N], dtype=torch.bfloat16, device=GPU_TYPE)

        def foo(x, y):
            return x.to(y.dtype) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

        # should be done in low precision, no arithmetic
        (
            FileCheck()
            .check("for k_idx")
            .check_not("to(tl.float32)")
            .check("dot")
            .run(code[0])
        )

        def foo(x, y):
            return (x.to(y.dtype) + 1) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)

        # should not be done in low precision, two kernels
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_downcast(self):
        # per heuristics, dont fuse a downcast into a mm because it would lead to more reads inside kernel
        M, K, N = (64, 128, 256)
        x = torch.rand([M, K], dtype=torch.float, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float16, device=GPU_TYPE)

        def foo(x, y):
            return x.to(y.dtype) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=3)

    @parametrize("sizes", ((64, 128, 256), (64, 64, 64), (64, 120, 64)))
    @parametrize("use_async_compile", (True, False))
    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_multiple_fusions(self, sizes, use_async_compile: bool):
        M, K, N = sizes

        def foo(x, y):
            return ((x - 1.1) @ (y + 1.1)) * 1.1

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        x = torch.rand([M, K], dtype=torch.float, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

        # check that we do not CSE any variables between prologues, epilogues
        FileCheck().check("def triton").check_count(
            "tl.full([1], 1.1, tl.float32)", 3, exactly=True
        ).check("tl.store").run(code[0])

    @unittest.skipIf(
        not has_triton_cuda_tma_device(), "Need device-side TMA support in Triton"
    )
    @unittest.skipIf(
        has_datacenter_blackwell_tma_device(),
        "mm_persistent_tma is shadowed by the Blackwell warp-specialized TMA template",
    )
    @config.patch(
        {
            "epilogue_fusion": True,
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 16,
            "triton.enable_persistent_tma_matmul": True,
        }
    )
    def test_addmm_prefix_producer_benchmarks_persistent_tma_choices(self):
        # mm_persistent_tma supports producer fusion into the addmm bias but not
        # into A or B, so it should be benchmarked only when the bias is fused.
        M = K = N = 128

        def computed_bias(a, b, bias):
            return torch.addmm(bias * 2.0 - 1.0, a, b)

        def computed_a(a, b, bias):
            return torch.addmm(bias, a * 2.0, b)

        a = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)
        bias = torch.randn(M, N, device=GPU_TYPE)

        orig_swap = ir.MultiTemplateBuffer.swap_as_triton_caller

        def benchmarked_template_names(fn):
            tried: list[str] = []

            def recording_swap(buf, caller):
                tried.append(caller.name)
                return orig_swap(buf, caller)

            torch._dynamo.reset()
            with (
                self.force_template_fusion_benchmark(),
                mock.patch.object(
                    ir.MultiTemplateBuffer, "swap_as_triton_caller", recording_swap
                ),
            ):
                out, code = run_and_get_code(torch.compile(fn), a, b, bias)
            self.assertEqual(out, fn(a, b, bias), atol=0.05, rtol=0.05)
            self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=None)
            return tried

        self.assertTrue(
            any(
                "persistent_tma" in name
                for name in benchmarked_template_names(computed_bias)
            )
        )
        self.assertFalse(
            any(
                "persistent_tma" in name
                for name in benchmarked_template_names(computed_a)
            )
        )

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    @parametrize("prologue_fusion", (True, False))
    @parametrize("epilogue_fusion", (True, False))
    def test_addmm_store_output_producer_and_consumer_fusion(
        self, prologue_fusion: bool, epilogue_fusion: bool
    ):
        M, K, N = 63, 120, 190

        def foo(a, b, bias):
            computed_bias = bias * 2.0 - 1.0
            return torch.relu(torch.addmm(computed_bias, a, b)) * 0.5

        a = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)
        bias = torch.randn(M, N, device=GPU_TYPE)

        with (
            config.patch(
                prologue_fusion=prologue_fusion, epilogue_fusion=epilogue_fusion
            ),
            self.force_template_fusion_benchmark(),
        ):
            out, code = run_and_get_code(torch.compile(foo), a, b, bias)

        self.assertEqual(out, foo(a, b, bias), atol=0.05, rtol=0.05)
        # Store-output producer fusion of the bias is controlled by epilogue_fusion
        # only; prologue_fusion doesn't affect it.
        if epilogue_fusion:
            self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=3)
        else:
            self.check_code(code[0], num_kernels=3, num_allocs=None, num_deallocs=None)

    @config.patch({"prologue_fusion": False, "epilogue_fusion": True})
    def test_epilogue_fusion_does_not_enable_input_prologue_fusion(self):
        M, K, N = 64, 128, 256
        x = torch.rand([M, K], dtype=torch.float16, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)

        def foo(x, y):
            return x.to(y.dtype) @ y

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @config.patch(
        {
            "prologue_fusion": False,
            "epilogue_fusion": True,
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_baddbmm_store_output_producer_fusion(self):
        batch, M, K, N = 4, 31, 48, 70

        def foo(a, b, bias):
            computed_bias = bias * 2.0 - 1.0
            return torch.baddbmm(computed_bias, a, b)

        a = torch.randn(batch, M, K, device=GPU_TYPE)
        b = torch.randn(batch, K, N, device=GPU_TYPE)
        bias = torch.randn(batch, M, N, device=GPU_TYPE)

        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(foo), a, b, bias)

        self.assertEqual(out, foo(a, b, bias), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=3)

    @fresh_cache()
    @mock.patch("torch._inductor.select_algorithm.TritonTemplate.test_cache", new=True)
    @config.patch(enable_caching_generated_triton_templates=True)
    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_shared_nonfusible_prefix_and_input_prologue(self):
        from torch._inductor.select_algorithm import TritonTemplateKernel

        M = K = N = 64
        saw_shared_input = False
        original_def_kernel = TritonTemplateKernel.def_kernel

        @functools.wraps(original_def_kernel)
        def disable_prefix_fusion(kernel, *argnames):
            nonlocal saw_shared_input
            if (
                kernel.prefix_inputs_fusion_indices
                and argnames
                and kernel.input_nodes[0].get_name()
                == kernel.input_nodes[kernel.prefix_args].get_name()
            ):
                saw_shared_input = True
                kernel.prefix_inputs_fusion_indices = ()
            return original_def_kernel(kernel, *argnames)

        def foo(x, b):
            computed = x * 2.0
            return torch.addmm(computed, computed, b)

        x = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)

        with (
            mock.patch.object(
                TritonTemplateKernel,
                "def_kernel",
                disable_prefix_fusion,
            ),
            self.force_template_fusion_benchmark(),
        ):
            out, code = run_and_get_code(torch.compile(foo), x, b)

        self.assertTrue(saw_shared_input)
        self.assertEqual(out, foo(x, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @parametrize(
        "prologue_fusion,epilogue_fusion",
        ((True, False), (False, True)),
    )
    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_shared_prefix_requires_both_placements(
        self, prologue_fusion: bool, epilogue_fusion: bool
    ):
        M = K = N = 64

        def foo(x, b):
            computed = x * 2.0
            return torch.addmm(computed, computed, b)

        x = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)

        with (
            config.patch(
                prologue_fusion=prologue_fusion,
                epilogue_fusion=epilogue_fusion,
            ),
            self.force_template_fusion_benchmark(),
        ):
            out, code = run_and_get_code(torch.compile(foo), x, b)

        self.assertEqual(out, foo(x, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_shared_intermediate_prefix_and_input_prologue_fusion(self):
        # The shared producer and its two branches form a multi-output pointwise
        # group. It must remain separate from the template rather than being
        # incorrectly routed to one template input's producer group.
        M = K = N = 64

        def foo(x, b):
            shared = x * 100.0
            computed_bias = shared * 2.0
            computed_a = shared * 3.0
            return torch.addmm(computed_bias, computed_a, b)

        x = torch.randn(M, K, device=GPU_TYPE) * 0.01
        b = torch.randn(K, N, device=GPU_TYPE)

        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(foo), x, b)

        self.assertEqual(out, foo(x, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=3, num_deallocs=4)

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_indirect_indexing_bias_fusion(self):
        M, K, N = 63, 120, 190
        rows, offset = 257, 7

        def foo(source, indices, a, b):
            computed_bias = source[indices, offset : offset + N]
            return torch.relu(torch.addmm(computed_bias, a, b)) * 0.5

        source = torch.randn(rows, N + offset + 3, device=GPU_TYPE)
        indices = torch.randint(0, rows, (M,), device=GPU_TYPE)
        a = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)

        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(foo), source, indices, a, b)

        self.assertEqual(out, foo(source, indices, a, b), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=4)
        # The index bounds check must survive in the store-output region.
        FileCheck().check("tl.dot").check("tl.device_assert").run(code[0])

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_addmm_prefix_prologue_fusion_multi_use(self):
        # computed_bias is also returned, so it must be materialized and its
        # producer is not fused into the template's store_output.
        M, K, N = 63, 120, 190

        def foo(a, b, bias):
            computed_bias = bias * 2.0 - 1.0
            return torch.addmm(computed_bias, a, b), computed_bias

        a = torch.randn(M, K, device=GPU_TYPE)
        b = torch.randn(K, N, device=GPU_TYPE)
        bias = torch.randn(M, N, device=GPU_TYPE)

        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(foo), a, b, bias)

        self.assertEqual(out, foo(a, b, bias), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=2, num_allocs=None, num_deallocs=None)

    @config.patch(
        {
            "max_autotune_gemm_backends": "Triton",
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    @parametrize("use_async_compile", (True, False))
    def test_pending_fusions_multiple(self, use_async_compile: bool):
        def multi_use(x, y):
            return (x @ x.T) * (y @ y.T)

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        x = torch.rand([128, 16], device=GPU_TYPE)
        y = torch.rand([128, 32], device=GPU_TYPE)

        # Mock benchmarks to keep this pending-fusion test focused on scheduler
        # behavior instead of noisy GPU microbenchmarks.
        benchmark_patches = (
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
        )

        with contextlib.ExitStack() as stack:
            for patcher in benchmark_patches:
                stack.enter_context(patcher)

            out, code = run_and_get_code(torch.compile(multi_use), x, y)

            FileCheck().check(get_func_call()).check_count(
                get_kernel_launch(), 2, exactly=True
            ).run(code[0])
            self.assertEqual(out, multi_use(x, y), atol=0.05, rtol=0.05)

            def resolve_pending(x):
                return (x @ x).relu()

            x = torch.rand([128, 128], device=GPU_TYPE)
            out, code = run_and_get_code(torch.compile(resolve_pending), x)
            FileCheck().check(get_func_call()).check_count(
                get_kernel_launch(), 1, exactly=True
            ).run(code[0])
            self.assertEqual(out, resolve_pending(x), atol=0.05, rtol=0.05)

    @config.patch(
        {
            "max_autotune_gemm_backends": "Triton",
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    @parametrize("use_async_compile", (True, False))
    def test_pending_fusion_pro_and_epi(self, use_async_compile: bool):
        def test_multiple_fusions(x):
            y = x.to(torch.float)
            return (y @ y).relu()

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        x = torch.rand([128, 128], dtype=torch.float16, device=GPU_TYPE)

        # Mock benchmarks as in test_pending_fusions_multiple: at 128x128 every
        # kernel is launch bound and the fusion decisions ride on a ~2 us margin.
        benchmark_patches = (
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
        )

        with contextlib.ExitStack() as stack:
            for patcher in benchmark_patches:
                stack.enter_context(patcher)

            out, code = run_and_get_code(torch.compile(test_multiple_fusions), x)
            FileCheck().check(get_func_call()).check_count(
                get_kernel_launch(), 1, exactly=True
            ).run(code[0])
            self.assertEqual(out, test_multiple_fusions(x), atol=0.05, rtol=0.05)

    @config.patch(
        {
            "benchmark_template_fusion": True,
            "max_template_fusion_benchmarked_choices": 3,
        }
    )
    def test_identical_template_epilogue_fusions(self):
        # The mm + relu pairs all render the same fused kernel, so they share
        # one async compile future. Each pair must still be benchmarked and
        # fused, leaving one template launch per pair.
        def fn(*xs):
            return tuple(torch.relu(x @ y) for x, y in zip(xs[::2], xs[1::2]))

        torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        args = [torch.randn(128, 128, device=GPU_TYPE) for _ in range(6)]
        with self.force_template_fusion_benchmark():
            out, code = run_and_get_code(torch.compile(fn), *args)

        self.assertEqual(out, fn(*args), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=3, num_allocs=None, num_deallocs=None)

    @parametrize("sizes", ((64, 128, 256), (128, 128, 128), (63, 120, 250)))
    @parametrize("use_async_compile", (True, False))
    def test_multiple_inputs(self, sizes, use_async_compile: bool):
        M, K, N = sizes

        def foo(x, y, z):
            return (x + y).to(torch.float) @ z

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        x = torch.rand([M, K], dtype=torch.float16, device=GPU_TYPE)
        y = torch.rand([M, K], dtype=torch.float16, device=GPU_TYPE)
        z = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)
        out_eager = foo(x, y, z)
        out, code = run_and_get_code(torch.compile(foo), x, y, z)
        self.assertEqual(out, out_eager, atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=3)

    def test_storage_offset_prologue(self):
        def foo(a):
            q = a[:64, :]
            k = a[64:, :]
            return torch.mm(q + 2, k - 2)

        inp = torch.randn(128, 64, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(foo), inp)
        self.assertEqual(out, foo(inp), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=1)

    @config.patch(realize_reads_threshold=1, realize_opcount_threshold=1)
    @parametrize("sizes", ((64, 128, 256), (128, 128, 128), (63, 120, 250)))
    @parametrize("use_async_compile", (True, False))
    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_prologue_multiple_nodes(self, sizes, use_async_compile: bool):
        M, K, N = sizes

        def foo(x, y):
            return ((((x * 2) - 1) / 2) @ (y * 4)) * 3.0

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        x = torch.rand([M, K], dtype=torch.float, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    @parametrize("K", (63, 64))
    def test_broadcast_x(self, K):
        def foo(x, y):
            return (x.expand([1, y.shape[0]]) + 1) @ y

        x = torch.rand([1, 1], dtype=torch.float, device=GPU_TYPE)
        y = torch.rand([K, 128], dtype=torch.float, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(foo, dynamic=True), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    def test_broadcast_y(self):
        def foo(x, y):
            return x @ y

        M = 20
        N = K = 1
        x = torch.rand([M, K], dtype=torch.float, device=GPU_TYPE)
        y = torch.rand([K, N], dtype=torch.float, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(x, 0)

        out, code = run_and_get_code(torch.compile(foo, dynamic=True), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_preserves_zero_analysis(self):
        fns = (
            (lambda x: x.relu(), False),  # preserves zero
            (lambda x: x + 1, True),  # does not
            (
                lambda x: torch.hypot(x, x),
                True,
            ),  # not handled in analysis, conservatively assume does not preserve
        )

        def foo(x, y, fn):
            return fn(x) @ y

        for fn, should_mask in fns:
            x = torch.rand([64, 127], dtype=torch.float, device=GPU_TYPE)
            y = torch.rand([127, 64], dtype=torch.float, device=GPU_TYPE)

            out, code = run_and_get_code(torch.compile(foo), x, y, fn)
            self.assertEqual(out, foo(x, y, fn), atol=0.05, rtol=0.05)
            self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)

            if should_mask:
                f = FileCheck().check("k_idx").check("a =").check_same("tl.where")
            else:
                f = FileCheck().check("k_idx").check("a =").check_not("tl.where")
            f.check("tl.dot").run(code[0])

    def test_preserves_zero_analysis_lowp_rounding_cast(self):
        from torch._inductor.analyze_preserves_zero_mask import PreservesZeros
        from torch._inductor.index_propagation import TypedExpr

        for dtype in (torch.float16, torch.bfloat16):
            # Rounding keeps a zero exact.
            analysis = PreservesZeros()
            zero = TypedExpr(sympy.Float(0), torch.float32)
            rounded = analysis.to_dtype(zero, dtype, use_compute_types=False)
            upcast = analysis.to_dtype(rounded, torch.float32)
            analysis.store("buf", sympy.Integer(0), upcast)
            self.assertTrue(analysis.store_preserves_zeros)

            # Rounding a nonzero value cannot be folded, so it is unknown.
            analysis = PreservesZeros()
            one = TypedExpr(sympy.Float(1), torch.float32)
            rounded = analysis.to_dtype(one, dtype, use_compute_types=False)
            upcast = analysis.to_dtype(rounded, torch.float32)
            analysis.store("buf", sympy.Integer(0), upcast)
            self.assertFalse(analysis.store_preserves_zeros)

    @config.patch(emulate_precision_casts=True)
    def test_upcast_lowp_prologue_with_rounding_cast(self):
        def foo(x, y):
            return x.relu().float() @ y

        x = torch.rand([64, 127], dtype=torch.bfloat16, device=GPU_TYPE)
        y = torch.rand([127, 64], dtype=torch.float, device=GPU_TYPE)
        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=1, num_deallocs=2)
        if config.triton.native_matmul:
            # native matmul preserves zero mask - need to optimize; see codegen/triton.py
            FileCheck().check("a =").check("tl.where").check("tl.dot").run(code[0])
        else:
            # relu and the rounding cast both keep masked zeros, so no mask is added
            FileCheck().check("a =").check_not("tl.where").check("tl.dot").run(code[0])

    @config.patch(realize_reads_threshold=1, realize_opcount_threshold=1)
    @parametrize("benchmark_fusion", (True, False))
    @parametrize("use_async_compile", (True, False))
    def test_prologue_read_into_both_inputs(
        self, benchmark_fusion, use_async_compile: bool
    ):
        M = K = 256

        # not supported today. it could be, but typically the pointwise nodes would get
        # inlined into separate nodes.

        def foo(x):
            y = (x + 1) * 2
            return y @ (y - 2)

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        with config.patch(benchmark_template_fusion=benchmark_fusion):
            x = torch.rand([M, K], dtype=torch.float, device=GPU_TYPE)

            out, code = run_and_get_code(torch.compile(foo), x)
            self.assertEqual(out, foo(x), atol=0.05, rtol=0.05)
            # not guaranteed to fuse, but still checking correctness
            if not benchmark_fusion:
                self.check_code(
                    code[0], num_kernels=2, num_allocs=None, num_deallocs=None
                )

    @config.patch(realize_reads_threshold=1, realize_opcount_threshold=1)
    @config.patch(allow_buffer_reuse=False)
    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_mismatched_prologue_group(self):
        def foo(x, y, z):
            a = (x + 2) * 2
            b = a * y
            return b @ z

        x = torch.rand([1, 256], device=GPU_TYPE)
        y = torch.rand([256, 256], device=GPU_TYPE)
        z = torch.rand([256, 128], device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(foo), x, y, z)
        self.assertEqual(out, foo(x, y, z), atol=0.05, rtol=0.05)
        # there's one more dealloc than there should be because of a buffer reuse. TODO:
        # not sure why disabling buffer reuse doesn't stop
        self.check_code(code[0], num_kernels=2, num_allocs=2, num_deallocs=4)

    @skipIfXpu
    @config.patch(
        {
            "max_autotune": True,
            "benchmark_template_fusion": True,
            "epilogue_fusion": True,
            "prologue_fusion": True,
        }
    )
    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    @parametrize("use_async_compile", (True, False))
    def test_lazy_template_fusion_multiple_candidates(self, use_async_compile: bool):
        """
        Test lazy evaluation of template fusions with multiple templates,
        multiple potential prologues, and a shared epilogue.

        This test creates a computation graph with:
        - 2 matmul templates (mm1, mm2)
        - Multiple prologue candidates for each template (type conversions + arithmetic)
        - A shared epilogue candidate that consumes both mm1 and mm2 outputs,
          creating a fusion opportunity with either template

        The lazy evaluation logic should:
        1. Defer fusion decisions until all candidates are identified
        2. Process epilogue fusions before prologue fusions
        3. Cache attempted fusions to avoid redundant compilation
        """

        def foo(a, b, c, d):
            # Prologues for first matmul: transform inputs a and b
            a_transformed = a.to(torch.float) + 1.0
            b_transformed = b.to(torch.float) * 2.0

            # Prologues for second matmul: transform inputs c and d
            c_transformed = c.to(torch.float) - 0.5
            d_transformed = d.to(torch.float) / 2.0

            # Two matmul templates
            mm1 = a_transformed @ b_transformed
            mm2 = c_transformed @ d_transformed

            # Shared epilogue: complex element-wise operations on both mm1 and mm2
            # This creates an epilogue node that could potentially fuse with either template
            # The chain of pointwise ops tests fusion of multiple operations
            combined = mm1 * mm2  # Multiply outputs from both matmuls
            normalized = (combined * 0.5 + 1.0).relu().tanh()

            return normalized

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        M, K, N = 64, 128, 64
        a = torch.rand([M, K], dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.rand([K, N], dtype=torch.bfloat16, device=GPU_TYPE)
        c = torch.rand([M, K], dtype=torch.bfloat16, device=GPU_TYPE)
        d = torch.rand([K, N], dtype=torch.bfloat16, device=GPU_TYPE)

        # Mock benchmarks to return deterministic results so fusion decisions
        # don't depend on noisy GPU microbenchmarks.
        with (
            mock.patch.object(
                Scheduler,
                "benchmark_fused_nodes",
                return_value=(1.0, ""),
            ),
            mock.patch.object(
                Scheduler,
                "benchmark_codegened_module",
                return_value=(0.5, ""),
            ),
        ):
            _, code = run_and_get_code(torch.compile(foo), a, b, c, d)
        FileCheck().check("tem_fused__to_copy_add_mm_mul").check(
            "to_copy_add_div_mm_mul_relu_sub_tanh_1"
        ).run(code[0])

    @config.patch(shape_padding=True)
    @config.patch(force_shape_pad=True)
    @parametrize("sizes", ((250, 245, 128), (250, 256, 128), (256, 128, 62)))
    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    def test_prologue_masked_load(self, sizes):
        M, K, N = sizes

        def foo(x, y):
            return x @ y

        x = torch.rand([250, 245], device=GPU_TYPE)
        y = torch.rand([245, 128], device=GPU_TYPE)

        # we should not attempt prologue fusion if it turns an aligned load
        # into an unaligned load
        out, code = run_and_get_code(torch.compile(foo), x, y)
        self.assertEqual(out, foo(x, y), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=3, num_allocs=3, num_deallocs=4)

    @unittest.skipIf(
        config.triton.native_matmul,
        "generated code is different in native matmul",
    )
    @config.patch({"test_configs.autotune_choice_desc_regex": "EVEN_K=False"})
    @parametrize("prologue", ("cast", "relu_cast"))
    def test_prologue_masked_k_load_fills_zero(self, prologue):
        # Only configs whose BLOCK_K does not divide K=48 are admitted, so the last
        # K step masks lanes of the fused B load. Those lanes feed tl.dot, and
        # zero-preserving prologues are not re-masked, so the load itself must fill
        # them with zeros.
        M, K, N = 64, 48, 128

        def foo(a, b_storage):
            b = b_storage[:, :K].t()
            if prologue == "relu_cast":
                b = b.relu()
            return a @ b.float()

        a = torch.randn(M, K, device=GPU_TYPE)
        # Pad every row of B's storage with NaN past column K.
        b_storage = torch.full(
            (N, 64), float("nan"), dtype=torch.float16, device=GPU_TYPE
        )
        b_storage[:, :K] = torch.randn(N, K, dtype=torch.float16, device=GPU_TYPE)

        out, code = run_and_get_code(torch.compile(foo), a, b_storage)
        self.assertEqual(out, foo(a, b_storage), atol=0.05, rtol=0.05)
        self.check_code(code[0], num_kernels=1, num_allocs=None, num_deallocs=None)
        masked_b_loads = [
            line
            for line in code[0].splitlines()
            if "tl.load(" in line and "b_mask" in line
        ]
        self.assertTrue(masked_b_loads, "expected a masked prologue load of B")
        for line in masked_b_loads:
            self.assertIn("other=", line)


def autotune_select_algorithm_wrapper_return_multi():
    def wrapper(*args, **kwargs):
        kwargs["return_multi_template"] = True
        return autotune_select_algorithm(*args, **kwargs)

    return wrapper


def benchmark_choice_override_timings(benchmark_request, *args, aten_time, triton_time):
    if isinstance(
        benchmark_request, (ExternKernelBenchmarkRequest, ExternKernelCaller)
    ):
        return aten_time
    elif isinstance(benchmark_request, (TritonBenchmarkRequest, TritonTemplateCaller)):
        return triton_time
    else:
        return float("inf")


def mock_benchmark_choice_wrapper(aten_time, triton_time):
    return functools.partial(
        benchmark_choice_override_timings, aten_time=aten_time, triton_time=triton_time
    )


@instantiate_parametrized_tests
class TestEpilogueFusionStaticAnalysis(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "max_autotune": True,
                    "autotune_fallback_to_aten": False,
                    "benchmark_template_fusion": False,
                    "prologue_fusion": False,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    @contextlib.contextmanager
    def get_common_patches(
        self,
        async_compile: bool,
        persistent_tma: bool,
        *,
        aten_time: float | None = None,
        triton_time: float | None = None,
        mock_n_spills: int | None = None,
        mock_fused_n_regs: int | None = None,
        mock_unfused_n_regs: int | None = None,
        epilogue_runtime: float | None = None,
    ):
        from torch._inductor.autotune_process import TritonBenchmarkRequest
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch._inductor.scheduler import BaseSchedulerNode

        common_patches = [
            config.patch(
                {
                    "triton.enable_persistent_tma_matmul": persistent_tma,
                    "compile_threads": 1
                    if not async_compile
                    else config.compile_threads,
                }
            ),
            mock.patch(
                "torch._inductor.kernel.mm.autotune_select_algorithm",
                autotune_select_algorithm_wrapper_return_multi(),
            ),
            fresh_cache(),
        ]

        if aten_time is not None and triton_time is not None:
            common_patches.extend(
                [
                    mock.patch.object(
                        AlgorithmSelectorCache,
                        "benchmark_choice",
                        mock_benchmark_choice_wrapper(aten_time, triton_time),
                    ),
                    mock.patch(
                        "torch._inductor.autotune_process.run_autotune_in_subprocess",
                        mock_benchmark_choice_wrapper(aten_time, triton_time),
                    ),
                ]
            )

        if mock_n_spills is not None or mock_fused_n_regs is not None:
            original_precompile = CachingAutotuner.precompile

            def mock_precompile(self, *args, **kwargs):
                original_precompile(self, *args, **kwargs)
                for launcher in self.launchers:
                    if mock_n_spills is not None:
                        launcher.n_spills = mock_n_spills
                    if mock_fused_n_regs is not None:
                        launcher.n_regs = mock_fused_n_regs

            common_patches.append(
                mock.patch.object(CachingAutotuner, "precompile", mock_precompile)
            )

        if mock_unfused_n_regs is not None:
            original_bmreq_precompile = TritonBenchmarkRequest.precompile

            def mock_bmreq_precompile(self):
                original_bmreq_precompile(self)
                self.n_regs = mock_unfused_n_regs

            common_patches.append(
                mock.patch.object(
                    TritonBenchmarkRequest, "precompile", mock_bmreq_precompile
                )
            )

        if epilogue_runtime is not None:
            common_patches.append(
                mock.patch.object(
                    BaseSchedulerNode,
                    "_get_estimated_runtime",
                    lambda node: epilogue_runtime,
                )
            )

        with contextlib.ExitStack() as stack:
            for p in common_patches:
                stack.enter_context(p)

            yield

    def _get_mm_inputs(self):
        """Common matmul inputs for epilogue fusion tests."""
        a = torch.randn(512, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(1024, 2048, device=GPU_TYPE, dtype=torch.bfloat16)
        return a, b

    def _get_mm_with_epilogue_fn(self):
        """Common function: matmul with type cast and add epilogue."""

        def f(a, b):
            return (a @ b).to(torch.float32) + 1.0

        return f

    @contextlib.contextmanager
    def _setup_mm_heuristic(self, use_async_compile: bool):
        """Setup MM heuristic with single GemmConfig and handle cleanup."""
        mm_heuristic = CUDAMMTemplateConfigHeuristic()
        original_mm_configs = mm_heuristic.mm_configs
        gemm_config = GemmConfig(64, 64, 32, 2, 4, group_m=8)
        mm_heuristic.mm_configs = [gemm_config]

        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        try:
            yield
        finally:
            mm_heuristic.mm_configs = original_mm_configs

    @unittest.skipIf(not has_triton_cuda_tma_device(), "Need TMA support in Triton")
    @skipIfXpu(msg="Bad tma config can be covered by XPU TMA")
    @unittest.skipIf(
        config.cpp_wrapper, "Skip static analysis codegen checks on cpp_wrapper"
    )
    @parametrize("use_async_compile", (True, False))
    def test_template_bad_epilogue_fusion(self, use_async_compile: bool):
        def f(a, b):
            return (a @ b).to(torch.float32)

        a = torch.randn(512, 1152, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(1152, 7680, device=GPU_TYPE, dtype=torch.bfloat16)

        if GPU_TYPE == "xpu":
            tma_heuristic = XPUPersistentTMATemplateConfigHeuristic()
            mm_heuristic = XPUMMTemplateConfigHeuristic()
        else:
            tma_heuristic = CUDAPersistentTMATemplateConfigHeuristic()
            mm_heuristic = CUDAMMTemplateConfigHeuristic()

        # Save original configs to restore later
        original_tma_mm_configs = tma_heuristic.mm_configs
        original_mm_mm_configs = mm_heuristic.mm_configs

        good_tma_config = GemmConfig(128, 64, 64, 4, 8, group_m=8)
        if use_async_compile:
            torch._inductor.async_compile.AsyncCompile.wait_pool_ready()

        original_compile_kernel = Scheduler.compile_kernel

        for simulate_fusion_failure in [True, False]:
            torch._dynamo.reset()
            tma_heuristic.mm_configs = [good_tma_config]
            # Regular mm template gets no configs
            mm_heuristic.mm_configs = []

            def mock_compile_kernel_fail_fusion(self, nodes, hint_override=None):
                fut, mod = original_compile_kernel(self, nodes, hint_override)

                if simulate_fusion_failure and len(nodes) > 1:
                    if fut is not None:

                        def failing_result_fn():
                            raise RuntimeError

                        return torch._inductor.codecache.LambdaFuture(
                            failing_result_fn, fut.future
                        ), mod
                    else:

                        class FailingPrecompile:
                            def precompile(self):
                                raise RuntimeError

                        mod.triton_ = FailingPrecompile()
                        return None, mod

                return fut, mod

            # Different paths:
            # benchmark_template_fusion: True -> always multi_template
            # causes benchmarking always
            # benchmark_template_fusion: False -> TritonTemplateBuffer
            # returns speedup_from_fusion automatically as True
            # What we want: force multi template -> no benchmarking with safety
            try:
                with (
                    self.get_common_patches(use_async_compile, True),
                    mock.patch(
                        "torch._inductor.autotune_process.run_autotune_in_subprocess",
                        mock_benchmark_choice_wrapper(
                            aten_time=float("inf"), triton_time=0.1
                        ),
                    ),
                    mock.patch.object(
                        AlgorithmSelectorCache,
                        "benchmark_choice",
                        mock_benchmark_choice_wrapper(
                            aten_time=float("inf"), triton_time=0.1
                        ),
                    ),
                    mock.patch.object(
                        Scheduler,
                        "compile_kernel",
                        mock_compile_kernel_fail_fusion,
                    ),
                ):
                    compiled_f = torch.compile(f, mode="max-autotune")
                    out, code = run_and_get_code(compiled_f, a, b)

                    if not simulate_fusion_failure:
                        # Fusion should occur
                        FileCheck().check("triton_tem_fused__to_copy_mm").run(code[0])
                    else:
                        # Fusion should fail to occur, unfused kernels
                        FileCheck().check("triton_tem_fused_mm").check(
                            "triton_poi_fused__to_copy"
                        ).run(code[0])

                    torch.testing.assert_close(out, f(a, b), atol=1e-2, rtol=1e-2)
            finally:
                # Restore original configs
                tma_heuristic.mm_configs = original_tma_mm_configs
                mm_heuristic.mm_configs = original_mm_mm_configs

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/179695")
    @unittest.skipIf(
        not HAS_CUDA_AND_TRITON, "Scheduler static analysis only tested on cuda"
    )
    @unittest.skipIf(
        config.cpp_wrapper, "Skip static analysis codegen checks on cpp_wrapper"
    )
    @parametrize(
        "test_case",
        [
            "spills_reject",  # High register spillage should reject fusion
            "timing_reject",  # Triton much slower than aten should reject fusion
            "accept_with_triton_faster",  # Low spills and good timing should accept fusion
            "accept_with_aten_faster",  # Fusion even if aten is slightly faster
        ],
    )
    @parametrize("use_async_compile", (True, False))
    def test_template_epilogue_fusion_static_analysis(
        self, test_case: str, use_async_compile: bool
    ):
        """
        Test static analysis decisions for matmul epilogue fusions.

        Tests the scheduler logic that decides whether to fuse epilogues without
        benchmarking, based on:
        1. Register spillage (n_spills <= 8 required for fusion)
        2. Runtime comparison (epilogue_runtime + ms_min_choice > choice_timings[choice])
        """
        if test_case == "spills_reject":
            mock_n_spills = 100
            triton_time = 0.1
            aten_time = float("inf")
            expect_fusion = False
        elif test_case == "timing_reject":
            mock_n_spills = 0
            triton_time = 100.0
            aten_time = 0.001
            expect_fusion = False
        elif test_case == "accept_with_triton_faster":
            mock_n_spills = 0
            triton_time = 0.1
            aten_time = float("inf")
            expect_fusion = True
        elif test_case == "accept_with_aten_faster":
            mock_n_spills = 0
            triton_time = 0.1
            aten_time = 0.09999
            expect_fusion = True
        else:
            raise RuntimeError("Invalid test case")

        f = self._get_mm_with_epilogue_fn()
        a, b = self._get_mm_inputs()

        with self._setup_mm_heuristic(use_async_compile):
            with self.get_common_patches(
                use_async_compile,
                False,
                aten_time=aten_time,
                triton_time=triton_time,
                mock_n_spills=mock_n_spills,
            ):
                compiled_f = torch.compile(f)
                _, code = run_and_get_code(compiled_f, a, b)

                if expect_fusion:
                    FileCheck().check("triton_tem_fused__to_copy_add_mm_0").run(code[0])
                elif triton_time < aten_time:
                    FileCheck().check("triton_tem_fused_mm").check(
                        "triton_poi_fused__to_copy"
                    ).run(code[0])
                else:
                    FileCheck().check_not("triton_tem_fused_mm").check(
                        "triton_poi_fused__to_copy"
                    ).run(code[0])

    @unittest.skipIf(
        not HAS_CUDA_AND_TRITON, "Scheduler static analysis only tested on cuda"
    )
    @unittest.skipIf(
        config.cpp_wrapper, "Skip static analysis codegen checks on cpp_wrapper"
    )
    @skipIfRocm(msg="Scheduler static analysis needs investigation on ROCm")
    @parametrize("fuse_epilogue", (True, False))
    @parametrize("use_async_compile", (True, False))
    def test_template_epilogue_fusion_extra_reads(
        self, fuse_epilogue: bool, use_async_compile: bool
    ):
        """Test epilogue fusion with extra reads (bias and scale tensors)."""

        def fn(x, w, bias, scale):
            out = torch.mm(x, w)
            return out * scale + bias

        torch._dynamo.reset()

        x = torch.randn(512, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(1024, 2048, device=GPU_TYPE, dtype=torch.bfloat16)
        bias = torch.randn(512, 2048, device=GPU_TYPE, dtype=torch.bfloat16)
        scale = torch.randn(512, 2048, device=GPU_TYPE, dtype=torch.bfloat16)

        epilogue_runtime = 0.5
        aten_time = 1.0
        unfused_time = aten_time + epilogue_runtime
        # 2 times extra bytes / 3
        estimated_fused = epilogue_runtime * 2 / 3

        if fuse_epilogue:
            # triton + 1 read / 2 extra memory ratio * epilogue_runtime
            # < aten_time + epilogue_runtime
            triton_time = unfused_time - estimated_fused - 0.01
        else:
            triton_time = unfused_time - estimated_fused + 0.01

        with self._setup_mm_heuristic(use_async_compile):
            with self.get_common_patches(
                use_async_compile,
                False,
                aten_time=aten_time,
                triton_time=triton_time,
                epilogue_runtime=epilogue_runtime,
                mock_fused_n_regs=32,
                mock_n_spills=0,
            ):
                compiled_fn = torch.compile(fn)
                _, code = run_and_get_code(compiled_fn, x, w, bias, scale)

                if fuse_epilogue:
                    FileCheck().check("triton_tem_fused_add_mm_mul").run(code[0])
                else:
                    FileCheck().check_not("triton_tem").check(
                        "triton_poi_fused_add_mul"
                    ).run(code[0])

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/179694")
    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/176115")
    @unittest.skipIf(
        not HAS_CUDA_AND_TRITON, "Scheduler static analysis only tested on cuda"
    )
    @unittest.skipIf(
        config.cpp_wrapper, "Skip static analysis codegen checks on cpp_wrapper"
    )
    @skipIfRocm(msg="Scheduler static analysis needs investigation on ROCm")
    @parametrize(
        "test_case",
        [
            "occupancy_ratio_accept",  # ratio > 0.5, accept via Branch B
            "occupancy_ratio_reject",  # ratio <= 0.5, reject
        ],
    )
    @parametrize("use_async_compile", (True, False))
    def test_template_epilogue_fusion_occupancy_ratio(
        self, test_case: str, use_async_compile: bool
    ):
        """
        Test occupancy ratio branch of _fuse_epilogue.

        Occupancy calculation (assuming regs_per_sm = 65536):
        blocks = regs_per_sm // (n_regs * threads_per_block)
        threads_per_block = num_warps * warp_size = 4 * 32 = 128
        """
        triton_time = 0.1
        epilogue_runtime = triton_time

        if test_case == "occupancy_ratio_accept":
            # blocks_unfused=5, blocks_fused=3, ratio=0.6 > 0.5 -> accept
            # aten slightly faster to verify fusion picks triton even when aten wins
            mock_unfused_n_regs, mock_fused_n_regs = 100, 160
            aten_time = 0.09
            expect_fusion = True
        elif test_case == "occupancy_ratio_reject":
            # blocks_unfused=8, blocks_fused=2, ratio=0.25 < 0.5 -> reject
            mock_unfused_n_regs, mock_fused_n_regs = 64, 200
            aten_time = 0.11
            expect_fusion = False
        else:
            raise RuntimeError("Invalid test case")

        f = self._get_mm_with_epilogue_fn()
        a, b = self._get_mm_inputs()

        with self._setup_mm_heuristic(use_async_compile):
            with self.get_common_patches(
                use_async_compile,
                False,
                aten_time=aten_time,
                triton_time=triton_time,
                mock_n_spills=0,
                mock_fused_n_regs=mock_fused_n_regs,
                mock_unfused_n_regs=mock_unfused_n_regs,
                epilogue_runtime=epilogue_runtime,
            ):
                compiled_f = torch.compile(f)
                _, code = run_and_get_code(compiled_f, a, b)

                if expect_fusion:
                    FileCheck().check("triton_tem_fused__to_copy_add_mm").run(code[0])
                else:
                    FileCheck().check("triton_tem_fused_mm").check(
                        "triton_poi_fused__to_copy"
                    ).run(code[0])

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/176114")
    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/176113")
    @unittest.skipIf(
        not HAS_CUDA_AND_TRITON, "Scheduler static analysis only tested on cuda"
    )
    @unittest.skipIf(
        config.cpp_wrapper, "Skip static analysis codegen checks on cpp_wrapper"
    )
    @skipIfRocm(msg="Scheduler static analysis needs investigation on ROCm")
    @parametrize(
        "test_case",
        [
            "memory_bound_accept",
            "memory_bound_reject_low_occupancy",
        ],
    )
    @parametrize("use_async_compile", (True, False))
    def test_template_epilogue_fusion_dominating_epilogue(
        self, test_case: str, use_async_compile: bool
    ):
        """
        Test memory-bound epilogue branch of _fuse_epilogue (Branch C).

        When Branches A and B fail (low occupancy), fusion can still be accepted
        if the epilogue is memory-bound (ms2 > 2*ms1) AND blocks_fused > 1.
        """
        triton_time = 0.1

        if test_case == "memory_bound_accept":
            # blocks_fused=2 > 1, ms2=0.3 > 2*ms1=0.2 -> Branch C accepts
            # aten slightly faster to verify fusion picks triton even when aten wins
            mock_unfused_n_regs, mock_fused_n_regs = 64, 256
            aten_time = 0.09
            epilogue_runtime = 0.3
            expect_fusion = True
        elif test_case == "memory_bound_reject_low_occupancy":
            # blocks_fused=1, ms2=0.3 > 2*ms1=0.2 BUT blocks_fused <= 1 -> reject
            mock_unfused_n_regs, mock_fused_n_regs = 64, 512
            aten_time = 0.11
            epilogue_runtime = 0.3
            expect_fusion = False
        else:
            raise RuntimeError("Invalid test case")

        f = self._get_mm_with_epilogue_fn()
        a, b = self._get_mm_inputs()

        with self._setup_mm_heuristic(use_async_compile):
            with self.get_common_patches(
                use_async_compile,
                False,
                aten_time=aten_time,
                triton_time=triton_time,
                mock_n_spills=0,
                mock_fused_n_regs=mock_fused_n_regs,
                mock_unfused_n_regs=mock_unfused_n_regs,
                epilogue_runtime=epilogue_runtime,
            ):
                compiled_f = torch.compile(f)
                _, code = run_and_get_code(compiled_f, a, b)

                if expect_fusion:
                    FileCheck().check("triton_tem_fused__to_copy_add_mm").run(code[0])
                else:
                    FileCheck().check("triton_tem_fused_mm").check(
                        "triton_poi_fused__to_copy"
                    ).run(code[0])

    @unittest.skipIf(
        not HAS_CUDA_AND_TRITON, "Scheduler static analysis only tested on cuda"
    )
    @parametrize("use_async_compile", (True, False))
    def test_epilogue_prologue_fusion_cache_preserved(self, use_async_compile: bool):
        def f(a, b):
            # Prologue: pointwise operation on input 'a' before matmul
            a_transformed = a + 1.0
            # Matmul
            mm_result = a_transformed @ b
            # Epilogue: pointwise operation on output after matmul
            return mm_result + 2.0

        torch._dynamo.reset()

        # Use float32 to avoid low precision heuristic rejection
        a = torch.randn(512, 1024, device=GPU_TYPE, dtype=torch.float32)
        b = torch.randn(1024, 2048, device=GPU_TYPE, dtype=torch.float32)

        triton_time = 0.1
        aten_time = float("inf")
        epilogue_runtime = 0.05

        # Always allow prologue fusion heuristics
        def always_allow_prologue(*args):
            return True

        with self._setup_mm_heuristic(use_async_compile):
            with self.get_common_patches(
                use_async_compile,
                False,
                aten_time=aten_time,
                triton_time=triton_time,
                mock_n_spills=0,
                epilogue_runtime=epilogue_runtime,
            ):
                # Enable prologue fusion so both epilogue and prologue are considered
                with config.patch(prologue_fusion=True):
                    # Bypass prologue heuristics that might reject the fusion
                    with mock.patch.object(
                        Scheduler,
                        "check_prologue_fusion_heuristics_fusable",
                        always_allow_prologue,
                    ):
                        compiled_f = torch.compile(f)
                        # If the bug exists, this will fail with:
                        # "ValueError: min() arg is an empty sequence"
                        # when get_min_choice() is called during prologue fusion
                        run_and_get_code(compiled_f, a, b)

    def test_fuse_epilogue_zero_unfused_occupancy(self):
        from torch._inductor.scheduler import _fuse_epilogue

        # 64-wide wavefronts: 200 regs * 8 warps * 64 lanes > 65536 regs per CU
        device_props = DeviceProperties(
            type="hip",
            index=0,
            multi_processor_count=304,
            cc=94,
            regs_per_multiprocessor=65536,
            warp_size=64,
        )
        self.assertFalse(
            _fuse_epilogue(
                ms1=0.1,
                ms2=0.3,
                unfused_n_regs=200,
                fused_n_regs=240,
                fused_n_spills=0,
                num_warps=8,
                device_props=device_props,
            )
        )


class _TDMFakeSizeVars:
    """Sizevars stand-in for the descriptor-checker host tests.

    Whenever the gfx1250 probe is false the checker falls through to the shared
    TMA stride and alignment validation, so a fake that answers only the TDM
    questions leaves those calls unimplemented. ``hints`` resolves backed
    symbols the way the force path does.
    """

    def __init__(self, hints=None, precomputed=None):
        self.hints = dict(hints or {})
        # ps<N> -> the composite extent it replaced, as SizeVarAllocator's
        # inv_precomputed_replacements records it.
        self.precomputed = dict(precomputed or {})

    def statically_known_true(self, expr):
        # A relational over a live symbol is not decidable without a shape
        # environment. Failing closed is what keeps the unforced descriptor
        # path conservative, so model that rather than guessing.
        expr = sympy.sympify(expr)
        return bool(expr) if expr in (sympy.true, sympy.false) else False

    def statically_known_equals(self, lhs, rhs):
        return sympy.sympify(lhs) == sympy.sympify(rhs)

    def replace_backed_symbols_with_hints(self, expr):
        return sympy.sympify(expr).subs(self.precomputed).subs(self.hints)

    def remove_precomputed_replacements(self, expr):
        return sympy.sympify(expr).subs(self.precomputed)


def _tdm_fake_kernel(**overrides):
    """Kernel stand-in supplying the attributes the block analysis reads.

    A bare Mock makes every attribute truthy, which silently routes the
    analysis into its persistent-reduction and combo-kernel branches and then
    fails on arithmetic against Mock objects.
    """
    from torch._inductor.codegen.simd import IterationRangesRoot

    kernel = mock.Mock(
        no_x_dim=False,
        persistent_reduction=False,
        is_combo_kernel=False,
        per_subkernel_blocks=False,
        fixed_config=None,
        tma_min_block_sizes={},
    )
    kernel.range_trees = [
        IterationRangesRoot(
            "xindex",
            sympy.Integer(1024),
            "x",
            0,
            kernel,
            is_loop=False,
            tensor_dim=0,
            grid_dim=0,
            has_zdim=False,
        )
    ]
    kernel.max_block.return_value = 1024
    kernel.index_to_str.side_effect = str
    kernel.features.strict_reduction_rblock.return_value = 0
    kernel.features.has_strict_multirow_reduction.return_value = False
    for name, value in overrides.items():
        setattr(kernel, name, value)
    return kernel


# These host-side tests validate ROCm-specific TDM logic; TDM hardware is not required.
@unittest.skipUnless(
    TEST_WITH_ROCM,
    "ROCm-specific TDM host-side test; no TDM-capable device required",
)
@instantiate_parametrized_tests
class TestTDMConfigDenseAndGeneric(TestCase):
    _PREREQS = "torch._inductor.utils._gfx1250_device_prereqs"

    def test_tdm_arch_gate_accepts_gfx1250_peer_targets(self):
        from torch._inductor.utils import is_gfx1250_arch

        self.assertTrue(is_gfx1250_arch("gfx1250"))
        self.assertTrue(is_gfx1250_arch("gfx1250:sramecc+:xnack-"))
        self.assertTrue(is_gfx1250_arch("gfx1250-strict"))
        self.assertTrue(is_gfx1250_arch("gfx1250-strict:sramecc+:xnack-"))
        self.assertFalse(is_gfx1250_arch("gfx0000"))
        self.assertFalse(is_gfx1250_arch("amd-gfx1250"))
        self.assertFalse(is_gfx1250_arch("amd-gfx1250-strict"))

    def test_tdm_device_prereqs_use_runtime_floor_and_backend_probe(self):
        from torch._inductor.utils import _gfx1250_device_prereqs, _rocm_version_tuple

        props = mock.Mock(gcnArchName="gfx1250:sramecc+:xnack-")
        device = torch.device("cuda")

        # _rocm_version_tuple memoizes a value that is fixed for a real process;
        # this test patches the version attributes, so drop the cache between
        # scenarios. Both attributes are patched because the tuple helper prefers
        # `rocm` and only falls back to `hip`.
        self.addCleanup(_rocm_version_tuple.cache_clear)

        _rocm_version_tuple.cache_clear()
        with (
            mock.patch("torch.version.rocm", "7.14.0"),
            mock.patch("torch.version.hip", "7.14"),
            mock.patch("torch.cuda.get_device_properties", return_value=props),
            mock.patch(
                "torch.utils._triton.has_triton_amd_tdm_device",
                return_value=False,
            ) as supports_tdm,
        ):
            self.assertFalse(_gfx1250_device_prereqs(device))
            supports_tdm.assert_called_once_with("gfx1250:sramecc+:xnack-")

        _rocm_version_tuple.cache_clear()
        with (
            mock.patch("torch.version.rocm", "7.14.0"),
            mock.patch("torch.version.hip", "7.14"),
            mock.patch("torch.cuda.get_device_properties", return_value=props),
            mock.patch(
                "torch.utils._triton.has_triton_amd_tdm_device",
                return_value=True,
            ),
        ):
            self.assertTrue(_gfx1250_device_prereqs(device))

        _rocm_version_tuple.cache_clear()
        with (
            mock.patch("torch.version.rocm", "7.13.0"),
            mock.patch("torch.version.hip", "7.13"),
            mock.patch("torch.cuda.get_device_properties") as get_props,
        ):
            self.assertFalse(_gfx1250_device_prereqs(device))
            # The version floor must short-circuit before the device probe.
            get_props.assert_not_called()

    @parametrize(
        "rocm,hip,expected",
        (
            ("7.14.0", "6.2.41133", (7, 14)),  # rocm wins over a differing hip
            (None, "7.14.41133", (7, 14)),  # absent rocm falls back to hip
            ("garbage", "7.14", (0, 0)),  # malformed rocm fails closed
            (None, None, (0, 0)),  # neither available
        ),
    )
    def test_rocm_version_tuple_prefers_sdk_and_fails_closed(self, rocm, hip, expected):
        # torch.version.rocm carries CMake's ROCM_VERSION_DEV, which is what
        # PyTorch's own ROCm component gates compare, so it wins over hip.
        from torch._inductor.utils import _rocm_version_at_least, _rocm_version_tuple

        self.addCleanup(_rocm_version_tuple.cache_clear)
        _rocm_version_tuple.cache_clear()
        with (
            mock.patch("torch.version.rocm", rocm),
            mock.patch("torch.version.hip", hip),
        ):
            self.assertEqual(_rocm_version_tuple(), expected)
            # Prove the TDM gate itself consumes that value, not just the parser.
            self.assertEqual(
                _rocm_version_at_least(7, 14), bool(hip) and expected >= (7, 14)
            )

    def test_tdm_backend_probe_strips_arch_features(self):
        from torch.utils._triton import has_triton_amd_tdm_device

        with mock.patch(
            "torch.utils._triton._has_triton_amd_tdm_device", return_value=True
        ) as supports_tdm:
            self.assertTrue(has_triton_amd_tdm_device("gfx1250:sramecc+:xnack-"))
        supports_tdm.assert_called_once_with("gfx1250")

    def test_tdm_template_rejects_descriptor_shapes_exceeding_int32(self):
        # Bare mocks cannot express this: get_dtype() would return a Mock, the
        # gate would reject at the dtype check, and the assertion below would
        # pass without the int32 bound ever being consulted. Use real layouts
        # and pair the rejection with an in-range control.
        from torch._inductor.utils import use_triton_tdm_template

        int32_max = torch.iinfo(torch.int32).max
        graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))())

        def make_mat(name, size):
            # Row-major, 128-byte-aligned outer stride, zero offset: the extent
            # is the only property that can decide admission.
            return Buffer(
                name=name,
                layout=FixedLayout(
                    torch.device("cuda"),
                    torch.float16,
                    size,
                    (size[1], 1),
                    0,
                ),
            )

        with (
            V.set_graph_handler(graph),
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch(self._PREREQS, return_value=True),
        ):
            self.assertTrue(
                use_triton_tdm_template(
                    make_mat("in_range_a", (128, 64)),
                    make_mat("in_range_b", (64, 128)),
                )
            )
            self.assertFalse(
                use_triton_tdm_template(
                    make_mat("oversized_a", (128, int32_max + 1)),
                    make_mat("oversized_b", (int32_max + 1, 128)),
                )
            )

    def test_tdm_template_checks_alignment_and_offset(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import use_triton_tdm_template
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)
        graph.unaligned_buffers.add("A")

        def make_mat(name, offset=0, size=(128, 128), stride=(128, 1)):
            return Buffer(
                name=name,
                layout=FixedLayout(
                    torch.device("cuda"),
                    torch.float16,
                    size,
                    stride,
                    offset,
                ),
            )

        with (
            V.set_graph_handler(graph),
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch(self._PREREQS, return_value=True) as device_prereqs,
        ):
            self.assertFalse(use_triton_tdm_template(make_mat("A"), make_mat("B")))
            self.assertFalse(
                use_triton_tdm_template(make_mat("C", offset=1), make_mat("B"))
            )
            self.assertTrue(
                use_triton_tdm_template(make_mat("C", offset=8), make_mat("B"))
            )
            self.assertFalse(
                use_triton_tdm_template(make_mat("C", stride=(65, 1)), make_mat("B"))
            )
            valid = (make_mat("C"), make_mat("B"))
            self.assertTrue(use_triton_tdm_template(*valid))
            # Disabling the shared switch must reject these same operands
            # without probing the device or Triton.
            device_prereqs.reset_mock()
            with config.patch({"triton.enable_persistent_tma_matmul": False}):
                self.assertFalse(use_triton_tdm_template(*valid))
            device_prereqs.assert_not_called()
            # Logical tails need not be 16-byte multiples when the descriptor
            # block and row stride satisfy the selected direct-path policy.
            self.assertTrue(
                use_triton_tdm_template(
                    make_mat("tail", size=(128, 65), stride=(128, 1)),
                    make_mat("B"),
                )
            )

            aligned_dim = graph.sizevars.shape_env.create_symbol(
                128,
                source=ConstantSource("aligned_dim"),
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            unaligned_dim = graph.sizevars.shape_env.create_symbol(
                65,
                source=ConstantSource("unaligned_dim"),
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            guards_before = len(graph.sizevars.shape_env.guards)
            self.assertTrue(
                use_triton_tdm_template(
                    make_mat(
                        "dynamic_aligned",
                        size=(128, aligned_dim),
                        stride=(aligned_dim, 1),
                    ),
                    make_mat("B"),
                )
            )
            # Admission may bound a dynamic dim, but must not pin it: the
            # phase separation is asserted in
            # test_tdm_admission_bounds_do_not_specialize.
            self.assertGreater(len(graph.sizevars.shape_env.guards), guards_before)
            self.assertFalse(
                use_triton_tdm_template(
                    make_mat(
                        "dynamic_unaligned",
                        size=(128, unaligned_dim),
                        stride=(unaligned_dim, 1),
                    ),
                    make_mat("B"),
                )
            )

    def test_tdm_rejected_operands_do_not_specialize_dynamic_shapes(self):
        # Admission is list-wide: no operand may be specialized until every
        # operand has been admitted. Order the accepted operand first, so the
        # test fails unless the guard-free pass covers the whole list -- a
        # per-operand implementation would already have specialized the
        # accepted one by the time the second is rejected.
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import use_triton_tdm_template
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        gm = make_fx(lambda: torch.zeros(2, 3))()
        graph = GraphLowering(gm)

        def make_mat(name, size, stride, offset=0):
            return Buffer(
                name=name,
                layout=FixedLayout(
                    torch.device("cuda"),
                    torch.float16,
                    size,
                    stride,
                    offset,
                ),
            )

        with (
            V.set_graph_handler(graph),
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch(self._PREREQS, return_value=True),
        ):
            accepted_dim = graph.sizevars.shape_env.create_symbol(
                128,
                source=ConstantSource("accepted_dim"),
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            rejected_dim = graph.sizevars.shape_env.create_symbol(
                65,
                source=ConstantSource("rejected_dim"),
                dynamic_dim=DimDynamic.DYNAMIC,
            )
            accepted = make_mat(
                "accepted",
                size=(128, accepted_dim),
                stride=(accepted_dim, 1),
            )
            rejected = make_mat(
                "rejected",
                size=(128, rejected_dim),
                stride=(rejected_dim, 1),
            )

            guards_before = len(graph.sizevars.shape_env.guards)
            self.assertFalse(use_triton_tdm_template(accepted, rejected))
            self.assertEqual(len(graph.sizevars.shape_env.guards), guards_before)

            # The reverse order must hold too: rejecting the first operand
            # cannot specialize it either.
            self.assertFalse(use_triton_tdm_template(rejected, accepted))
            self.assertEqual(len(graph.sizevars.shape_env.guards), guards_before)

    def test_tdm_descriptor_orientation_uses_unit_stride_dimension(self):
        from torch._inductor.utils import tdm_descriptor_row_major

        class FakeSizeVars:
            @staticmethod
            def replace_backed_symbols_with_hints(expr):
                return expr

            @staticmethod
            def statically_known_equals(expr, val):
                return expr == val

        def make_mat(strides):
            mat = mock.Mock()
            mat.get_stride.return_value = strides
            return mat

        with V.set_graph_handler(mock.Mock(sizevars=FakeSizeVars())):
            self.assertIs(tdm_descriptor_row_major(make_mat([128, 1])), True)
            self.assertIs(tdm_descriptor_row_major(make_mat([1, 128])), False)
            self.assertIsNone(tdm_descriptor_row_major(make_mat([128, 4])))
            self.assertIsNone(tdm_descriptor_row_major(make_mat([1, 1])))

    def test_tdm_descriptor_block_filter_is_orientation_aware(self):
        from torch._inductor.heuristics.template.triton import (
            _filter_tdm_descriptor_block_configs,
            ROCmGemmConfig,
        )

        configs = [
            ROCmGemmConfig(32, 64, 64, 1, 4, group_m=8),
            ROCmGemmConfig(64, 32, 64, 1, 4, group_m=8),
            ROCmGemmConfig(64, 64, 64, 1, 4, group_m=8),
        ]
        self.assertEqual(
            [
                (config.block_m, config.block_n, config.block_k)
                for config in _filter_tdm_descriptor_block_configs(
                    configs,
                    2,
                    a_row_major=False,
                    b_row_major=True,
                )
            ],
            [(64, 64, 64)],
        )

    @staticmethod
    def _exact_layout_guards(shape_env, symbols):
        """Guards that pin a symbol's value, excluding broad range bounds.

        Calibrated by the caller before it is trusted -- a classifier that
        silently counted nothing would make every phase assertion below vacuous.
        """
        return sum(
            isinstance(guard[0], sympy.Equality)
            and bool(guard[0].free_symbols & symbols)
            for guard in shape_env.guards
        )

    def test_tdm_config_filtering_rejects_invalid_dtype_size(self):
        # The empty-pool cases are the point: validation used to live inside the
        # per-config predicate, so a pool that started empty skipped it and
        # reported success for metadata that cannot be used.
        from torch._inductor.heuristics.template.triton import (
            _tdm_block_aligned,
            ROCmPersistentTDMTemplateConfigHeuristic,
        )

        heuristic = ROCmPersistentTDMTemplateConfigHeuristic()
        pools = {
            "empty": [],
            "nonempty": heuristic.persistent_mm_configs,
        }
        self.assertTrue(pools["nonempty"])
        for label, pool in pools.items():
            for dtype_size in (0, -2):
                with self.subTest(pool=label, dtype_size=dtype_size):
                    with self.assertRaisesRegex(AssertionError, "positive dtype_size"):
                        heuristic.preprocess_mm_configs(
                            128,
                            128,
                            128,
                            pool,
                            dtype_size=dtype_size,
                            op_name="mm",
                            tdm_a_row_major=True,
                            tdm_b_row_major=True,
                        )

        # Positive control on the real itemsize path, not a magic integer.
        for dtype in (torch.float16, torch.bfloat16):
            self.assertGreater(dtype.itemsize, 0)
            self.assertTrue(_tdm_block_aligned(64, dtype.itemsize))

    def test_tdm_dense_block_legality_is_separate_from_128_byte_policy(self):
        # Dense counterpart to test_flex_head_dim_32_is_legal_but_rejected_by
        # _policy. A 64-byte BF16 block is descriptor-legal and rejected by
        # policy alone, so relaxing the provisional 128-byte policy must not
        # take the >=16-byte frontend rule with it.
        from torch._inductor.heuristics.template.triton import (
            _tdm_block_direct_path,
            _tdm_block_legal,
        )

        itemsize = torch.bfloat16.itemsize
        self.assertEqual(32 * itemsize, 64)
        self.assertTrue(_tdm_block_legal(32, itemsize))
        self.assertFalse(_tdm_block_direct_path(32, itemsize))

        # Below the frontend threshold: illegal regardless of policy.
        self.assertFalse(_tdm_block_legal(4, itemsize))
        # At 128 bytes: legal and selected.
        self.assertTrue(_tdm_block_legal(64, itemsize))
        self.assertTrue(_tdm_block_direct_path(64, itemsize))

    def test_tdm_int32_bounds_install_one_guard_and_none_on_rejection(self):
        # The whole point of checking the operand list at once: an admitted list
        # installs a single combined bound, and a rejected one installs nothing
        # -- not even the negated bound `guard_or_false` would append if it were
        # handed a conjunction whose hint is already out of range.
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import _descriptor_shapes_fit_in_int32
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))())
        shape_env = graph.sizevars.shape_env
        int32_max = torch.iinfo(torch.int32).max

        def make_dim(name, hint):
            return shape_env.create_symbol(
                hint, source=ConstantSource(name), dynamic_dim=DimDynamic.DYNAMIC
            )

        with V.set_graph_handler(graph):
            a, b = make_dim("fits_a", 128), make_dim("fits_b", 256)
            before = len(shape_env.guards)
            self.assertTrue(
                _descriptor_shapes_fit_in_int32([[a, 64], [b, 64]], add_guards=True)
            )
            installed = shape_env.guards[before:]
            self.assertEqual(len(installed), 1)
            self.assertEqual(
                set(installed[0][0].atoms(sympy.Le)),
                {sympy.Le(a, int32_max), sympy.Le(b, int32_max)},
            )

            # A later operand out of range rejects the whole list guard-free.
            for bad in (make_dim("too_big", int32_max + 1), int32_max + 1):
                before = len(shape_env.guards)
                self.assertFalse(
                    _descriptor_shapes_fit_in_int32(
                        [[make_dim(f"ok{bad}", 128), 64], [bad, 64]], add_guards=True
                    )
                )
                self.assertEqual(len(shape_env.guards), before)

    def test_tdm_admission_bounds_do_not_specialize(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.utils import (
            commit_tdm_operand_layout,
            use_triton_tdm_template,
        )
        from torch.fx.experimental.symbolic_shapes import DimDynamic

        graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))())
        shape_env = graph.sizevars.shape_env

        def make_dim(name, hint):
            return shape_env.create_symbol(
                hint, source=ConstantSource(name), dynamic_dim=DimDynamic.DYNAMIC
            )

        def make_mat(name, dim):
            return Buffer(
                name=name,
                layout=FixedLayout(
                    torch.device("cuda"), torch.float16, (128, dim), (dim, 1), 0
                ),
            )

        # Calibrate the classifier: a range bound must not read as exact, and a
        # pinned value must.
        cal_bound, cal_pin = make_dim("cal_bound", 128), make_dim("cal_pin", 128)
        with V.set_graph_handler(graph):
            graph.sizevars.guard_or_false(
                sympy.Le(cal_bound, torch.iinfo(torch.int32).max)
            )
            self.assertEqual(self._exact_layout_guards(shape_env, {cal_bound}), 0)
            graph.sizevars.guard_int(cal_pin)
            self.assertEqual(self._exact_layout_guards(shape_env, {cal_pin}), 1)

        dim = make_dim("admitted_dim", 128)
        symbols = {dim}
        with (
            V.set_graph_handler(graph),
            config.patch({"triton.enable_persistent_tma_matmul": True}),
            mock.patch(self._PREREQS, return_value=True),
        ):
            self.assertTrue(
                use_triton_tdm_template(make_mat("a", dim), make_mat("b", dim))
            )
            self.assertEqual(self._exact_layout_guards(shape_env, symbols), 0)

            # Only the commit phase may specialize.
            commit_tdm_operand_layout(make_mat("a", dim), make_mat("b", dim))
            self.assertGreater(self._exact_layout_guards(shape_env, symbols), 0)

    def _drive_tdm_heuristic(self, generated, commit=None):
        """Drive the TDM wrapper over an injected config list.

        Scope: this exercises the real
        ``ROCmPersistentTDMTemplateConfigHeuristic._get_template_configs_impl``
        but *replaces* ``MMTemplateConfigMixin._get_template_configs_impl``, so
        block filtering, ``_scale_mm_configs``, the post-scaling
        ``tdm_exclude`` re-check, Origami and ``_report_empty_tdm_pool`` do not
        run. It proves the commit ordering of the wrapper, not that production
        preprocessing produces the empty or nonempty pool in the first place.
        An integration test that starts from real configs and is emptied by
        post-scaling ``tdm_exclude`` still needs a built environment.
        """
        from torch._inductor.heuristics.template import triton as tdm_heuristics
        from torch._inductor.heuristics.template.triton import (
            MMTemplateConfigMixin,
            ROCmPersistentTDMTemplateConfigHeuristic,
        )
        from torch._inductor.kernel_inputs import MMKernelInputs

        mat1, mat2 = mock.Mock(), mock.Mock()
        kernel_inputs = MMKernelInputs([mat1, mat2], mat1_idx=0, mat2_idx=1)
        patched_commit = (
            mock.patch.object(tdm_heuristics, "commit_tdm_operand_layout", commit)
            if commit is not None
            else mock.patch.object(tdm_heuristics, "commit_tdm_operand_layout")
        )
        with (
            mock.patch.object(
                tdm_heuristics, "tdm_descriptor_row_major", side_effect=[True, True]
            ),
            mock.patch.object(tdm_heuristics, "get_num_sms", return_value=1),
            mock.patch.object(
                MMTemplateConfigMixin,
                "_get_template_configs_impl",
                return_value=iter(generated),
            ),
            patched_commit as commit_mock,
        ):
            heuristic = ROCmPersistentTDMTemplateConfigHeuristic()
            configs = list(heuristic._get_template_configs_impl(kernel_inputs, "mm"))
        return configs, commit_mock, (mat1, mat2)

    def test_tdm_empty_config_set_does_not_commit(self):
        # Wrapper-level: see _drive_tdm_heuristic for what is mocked. The
        # defect this ordering exists to prevent is every config being removed
        # by filtering or shape-hint scaling with the graph left specialized.
        configs, commit, _ = self._drive_tdm_heuristic([])
        self.assertEqual(configs, [])
        commit.assert_not_called()

    def test_tdm_nonempty_config_set_commits_once(self):
        configs, commit, operands = self._drive_tdm_heuristic(
            [{"BLOCK_M": 64}, {"BLOCK_M": 128}]
        )
        self.assertEqual(len(configs), 2)
        self.assertTrue(all(c["TMA_EXPERIMENTAL_API"] is False for c in configs))
        commit.assert_called_once_with(*operands)

    def test_tdm_commit_failure_is_not_swallowed(self):
        # A failed commit means admission and commitment disagree. That is a
        # bug, not an ordinary "no candidates" outcome, so it must propagate.
        with self.assertRaises(AssertionError):
            self._drive_tdm_heuristic(
                [{"BLOCK_M": 64}],
                commit=mock.Mock(side_effect=AssertionError("revalidation failed")),
            )

    def test_tdm_commit_revalidates_rather_than_trusting_admission(self):
        # Helper-level only: the operand is invalid on entry, so this shows the
        # helper refuses to specialize it. It does not demonstrate the full
        # admit-then-invalidate-then-commit sequence, which needs the real
        # preprocessing pipeline and therefore a built environment.
        from torch._inductor.utils import commit_tdm_operand_layout

        graph = GraphLowering(make_fx(lambda: torch.zeros(2, 3))())
        unaligned = Buffer(
            name="unaligned",
            layout=FixedLayout(
                torch.device("cuda"), torch.float16, (128, 65), (65, 1), 0
            ),
        )
        with V.set_graph_handler(graph):
            with self.assertRaisesRegex(AssertionError, "commit revalidation failed"):
                commit_tdm_operand_layout(unaligned, unaligned)

    def test_tdm_config_filtering_requires_injected_orientation(self):
        # Defaulting the orientation would silently filter tiles against the
        # wrong contiguous extent and admit misaligned descriptor blocks, so a
        # caller that reaches a uses_tdm_configs heuristic without going
        # through one must fail loudly instead.
        from torch._inductor.heuristics.template.triton import (
            _tdm_descriptor_orientation,
            ROCmPersistentTDMTemplateConfigHeuristic,
        )

        self.assertEqual(
            _tdm_descriptor_orientation(
                {"tdm_a_row_major": False, "tdm_b_row_major": True}
            ),
            (False, True),
        )
        for incomplete in ({}, {"tdm_a_row_major": True}, {"tdm_b_row_major": True}):
            with self.assertRaisesRegex(AssertionError, "tdm_._row_major"):
                _tdm_descriptor_orientation(incomplete)

        heuristic = ROCmPersistentTDMTemplateConfigHeuristic()
        self.assertTrue(heuristic.uses_tdm_configs)
        with self.assertRaisesRegex(AssertionError, "tdm_._row_major"):
            next(
                heuristic.preprocess_mm_configs(
                    128,
                    128,
                    128,
                    heuristic.persistent_mm_configs,
                    dtype_size=2,
                    op_name="mm",
                )
            )

    def test_persistent_descriptor_source_uses_stable_api(self):
        from torch._inductor.kernel.mm_common import load_kernel_template

        source = load_kernel_template("triton_persistent_tma_mm")
        self.assertIn("make_tensor_descriptor", source)
        self.assertIn("load_tensor_descriptor", source)

    def test_tdm_config_policy_uses_backend_stage_policy(self):
        from torch._inductor.heuristics.template.triton import (
            ROCmPersistentTDMTemplateConfigHeuristic,
        )

        heuristic = ROCmPersistentTDMTemplateConfigHeuristic()
        self.assertTrue(heuristic.uses_tdm_configs)
        self.assertEqual(heuristic.mm_configs, heuristic.persistent_mm_configs)
        for configs in (heuristic.mm_configs, heuristic.exhaustive_configs):
            filtered_configs = heuristic._filter_configs(configs)
            self.assertTrue(filtered_configs)
            self.assertTrue(
                all(
                    config.num_stages == heuristic.default_num_stages
                    for config in filtered_configs
                )
            )

    def test_tdm_addmm_heuristic_composes_current_addmm_mixin(self):
        from torch._inductor.heuristics.template.triton import (
            ROCmAddMMPersistentTDMTemplateConfigHeuristic,
        )
        from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin

        self.assertTrue(
            issubclass(ROCmAddMMPersistentTDMTemplateConfigHeuristic, AddMMConfigMixin)
        )

    def test_tdm_generic_descriptor_gate_composes_optins(self):
        from torch._inductor.utils import use_gfx1250_descriptor_codegen

        device = torch.device("cuda")
        base = {"triton.use_tensor_descriptor": True, "assume_aligned_inputs": True}
        with mock.patch(self._PREREQS, return_value=True):
            with config.patch(base):
                self.assertTrue(use_gfx1250_descriptor_codegen(device))
            for option in base:
                with config.patch({**base, option: False}):
                    self.assertFalse(use_gfx1250_descriptor_codegen(device))
        # Same enabled config, capability false: the device probe contains it.
        with mock.patch(self._PREREQS, return_value=False), config.patch(base):
            self.assertFalse(use_gfx1250_descriptor_codegen(device))

    def test_tdm_generic_descriptor_checker_enforces_shape_bounds(self):
        from torch._inductor.codegen.triton import (
            BlockParameters,
            TMACompatibilityChecker,
            TritonSymbols,
        )
        from torch.utils._sympy.symbol import SymT

        kernel = _tdm_fake_kernel()
        graph = mock.Mock(sizevars=_TDMFakeSizeVars())
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        with (
            V.set_graph_handler(graph),
            mock.patch(
                "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                return_value=True,
            ) as capable,
        ):
            checker = TMACompatibilityChecker(
                kernel, torch.float16, for_store=False, force=False
            )
            self.assertTrue(checker.can_use_tma())
            self.assertFalse(
                checker.are_block_parameters_compatible(
                    BlockParameters(shape=[128] * 6)
                )
            )
            self.assertFalse(
                checker.are_block_parameters_compatible(
                    BlockParameters(shape=[torch.iinfo(torch.int32).max + 1])
                )
            )
            # The probe reaches uncached device properties, so one checker must
            # resolve capability once across both methods and all three calls.
            capable.assert_called_once()

        # A false result must cache too: an early return is not a cache miss.
        # With the probe false the rank and int32 rules are skipped and the
        # checker continues into the shared TMA stride validation, so this needs
        # a complete descriptor rather than a bare shape. The final stride is
        # deliberately non-unit: that is rejected before any tiling analysis, so
        # the assertion stays about caching and needs no CUDA hardware.
        with (
            V.set_graph_handler(graph),
            mock.patch(
                "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                return_value=False,
            ) as incapable,
            # Reached because the gfx1250 short-circuit no longer applies; the
            # real call requires a device this host test does not have.
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            checker = TMACompatibilityChecker(
                kernel, torch.float16, for_store=False, force=False
            )
            # use_tensor_descriptor is off by default, so the CUDA/XPU branch
            # cannot rescue the disabled gfx1250 path.
            self.assertFalse(checker.can_use_tma())
            self.assertFalse(
                checker.are_block_parameters_compatible(
                    BlockParameters(
                        shape=[128, 128],
                        block_shape=[TritonSymbols.block_sizes[SymT.XBLOCK]] * 2,
                        strides=[128, 2],
                        offsets=[0, 0],
                    )
                )
            )
            incapable.assert_called_once()

    def test_tdm_generic_descriptor_checker_force_path_enforces_shape_bounds(self):
        from torch._inductor.codegen.triton import (
            BlockParameters,
            TMACompatibilityChecker,
            TritonSymbols,
        )
        from torch.utils._sympy.symbol import SymT

        xblock = TritonSymbols.block_sizes[SymT.XBLOCK]
        extent = sympy.Symbol("s0", integer=True, positive=True)
        int32_max = torch.iinfo(torch.int32).max
        kernel = _tdm_fake_kernel()

        def compatible(block_params, *, force, hints=None):
            graph = mock.Mock(sizevars=_TDMFakeSizeVars(hints))
            graph.get_current_device_or_throw.return_value = torch.device("cuda")
            with (
                V.set_graph_handler(graph),
                mock.patch(
                    "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                    return_value=True,
                ),
            ):
                return TMACompatibilityChecker(
                    kernel, torch.float16, for_store=False, force=force
                ).are_block_parameters_compatible(block_params)

        def descriptor(extent_expr):
            # Rank 1 makes the outer-stride rule vacuous, so these assertions
            # isolate the extent range check from the alignment rules.
            return BlockParameters(
                shape=[extent_expr],
                block_shape=[xblock],
                strides=[1],
                offsets=[0],
            )

        # Constant extents behave the same with and without force.
        for force in (True, False):
            self.assertFalse(compatible(BlockParameters(shape=[128] * 6), force=force))
            self.assertFalse(compatible(descriptor(int32_max + 1), force=force))

        # A complete, valid descriptor must be accepted rather than merely "not
        # rejected"; otherwise the negative cases could pass for the wrong
        # reason, which is what left the earlier revision of this test vacuous.
        self.assertTrue(compatible(descriptor(1024), force=True))
        self.assertTrue(compatible(descriptor(1024), force=False))

        # force decides on hints, so a backed symbol resolves in both
        # directions instead of being rejected for being symbolic.
        self.assertTrue(
            compatible(descriptor(extent), force=True, hints={extent: 1024})
        )
        self.assertFalse(
            compatible(descriptor(extent), force=True, hints={extent: int32_max + 1})
        )

        # Without force the same symbolic extent is not statically decidable,
        # so the checker stays conservative even when a hint would be in range.
        self.assertFalse(
            compatible(descriptor(extent), force=False, hints={extent: 1024})
        )


class TestTensorDescriptorCompatibility(TestCase):
    def test_tdm_generic_descriptor_checker_preserves_backend_dtype_policy(self):
        from torch._inductor.codegen.triton import TMACompatibilityChecker

        kernel = _tdm_fake_kernel()

        def can_use(device, dtype, *, gfx1250):
            graph = mock.Mock(sizevars=_TDMFakeSizeVars())
            graph.get_current_device_or_throw.return_value = device
            with (
                V.set_graph_handler(graph),
                mock.patch(
                    "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                    return_value=gfx1250,
                ),
                mock.patch(
                    "torch._inductor.codegen.triton.has_triton_stable_tma_api",
                    return_value=True,
                ),
                mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            ):
                return TMACompatibilityChecker(
                    kernel, dtype, for_store=False, force=False
                ).can_use_tma()

        cuda, xpu = torch.device("cuda"), torch.device("xpu")

        # gfx1250 selects the narrower TDM table, which has no FP8 entry. The
        # config gates live inside the mocked capability helper, so these cases
        # need no config patch.
        self.assertTrue(can_use(cuda, torch.float16, gfx1250=True))
        self.assertTrue(can_use(cuda, torch.bfloat16, gfx1250=True))
        self.assertTrue(can_use(cuda, torch.float32, gfx1250=True))
        self.assertFalse(can_use(cuda, torch.float8_e4m3fn, gfx1250=True))
        self.assertFalse(can_use(cuda, torch.int32, gfx1250=True))

        # With the AMD probe false, the shared CUDA and XPU paths must keep the
        # wider TMA table. FP8 and int32 are the discriminating dtypes: they are
        # accepted here and rejected above, which is what shows this change
        # narrowed only the gfx1250 policy rather than the shared one.
        with config.patch(
            {"triton.use_tensor_descriptor": True, "assume_aligned_inputs": True}
        ):
            for backend in (cuda, xpu):
                self.assertTrue(can_use(backend, torch.float16, gfx1250=False))
                self.assertTrue(can_use(backend, torch.float8_e4m3fn, gfx1250=False))
                self.assertTrue(can_use(backend, torch.int32, gfx1250=False))

    def test_tdm_generic_descriptor_checker_force_path_skips_unused_shape_hints(self):
        from torch._inductor.codegen.triton import (
            BlockParameters,
            TMACompatibilityChecker,
            TritonSymbols,
        )
        from torch.utils._sympy.symbol import SymT

        extent = sympy.Symbol("shape_extent", integer=True, positive=True)
        sizevars = _TDMFakeSizeVars({extent: 1024})
        graph = mock.Mock(sizevars=sizevars)
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        block_params = BlockParameters(
            shape=[extent],
            block_shape=[TritonSymbols.block_sizes[SymT.XBLOCK]],
            strides=[1],
            offsets=[0],
        )
        with (
            V.set_graph_handler(graph),
            mock.patch(
                "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                return_value=False,
            ),
            mock.patch.object(
                sizevars,
                "replace_backed_symbols_with_hints",
                wraps=sizevars.replace_backed_symbols_with_hints,
            ) as resolve_hint,
        ):
            checker = TMACompatibilityChecker(
                _tdm_fake_kernel(), torch.float16, for_store=False, force=True
            )
            self.assertTrue(checker.are_block_parameters_compatible(block_params))
            # Stride and offset still need hints; the unused shape does not.
            resolve_hint.assert_any_call(1)
            resolve_hint.assert_any_call(sympy.Integer(0))
            self.assertNotIn(mock.call(extent), resolve_hint.call_args_list)

    def test_tdm_generic_unforced_bound_expands_precomputed_extent(self):
        # BlockDescriptorOptions.create rewrites a composite extent through
        # lookup_precomputed_size, so the descriptor carries an opaque ps<N>
        # with no ShapeEnv range of its own. The unforced int32 bound must
        # expand it first, or a provably bounded extent is rejected. Uses a
        # real SizeVarAllocator/ShapeEnv: the hand-written fake cannot
        # reproduce this representation change.
        from torch._inductor.codegen.triton import (
            BlockParameters,
            TMACompatibilityChecker,
            TritonSymbols,
        )
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from torch.utils._sympy.symbol import SymT
        from torch.utils._sympy.value_ranges import ValueRanges

        shape_env = ShapeEnv()
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        s1 = sympy.Symbol("s1", integer=True, positive=True)
        for symbol in (s0, s1):
            shape_env.var_to_range[symbol] = ValueRanges(2, 1024)
        sizevars = SizeVarAllocator(shape_env)

        extent = sizevars.lookup_precomputed_size(s0 * s1)
        self.assertTrue(extent.name.startswith("ps"))
        # The replacement symbol alone carries no bound.
        self.assertNotIn(extent, shape_env.var_to_range)

        graph = mock.Mock(sizevars=sizevars)
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        block_params = BlockParameters(
            shape=[extent],
            block_shape=[TritonSymbols.block_sizes[SymT.XBLOCK]],
            strides=[1],
            offsets=[0],
        )
        with (
            V.set_graph_handler(graph),
            mock.patch(
                "torch._inductor.codegen.triton.use_gfx1250_descriptor_codegen",
                return_value=True,
            ),
        ):
            checker = TMACompatibilityChecker(
                _tdm_fake_kernel(), torch.float16, for_store=False, force=False
            )
            # 2 <= s0, s1 <= 1024 bounds s0*s1 by 2**20, well inside int32.
            self.assertTrue(checker.are_block_parameters_compatible(block_params))


def simple_fn():
    return 42


class TestMaxAutotuneAsyncPipelined(TestMaxAutotune, TestEpilogueFusionStaticAnalysis):
    """Tests for AsyncPipelinedAutotuning path."""

    SKIP_TESTS = {
        "test_inf_timing": "Logs not consistent with async pipelined autotuning",
        "test_non_contiguous_input_mm_plus_mm": "Flaky on trunk",
        "test_autotune_device_guard": "Flaky on trunk",
        "test_template_bad_epilogue_fusion": "Benchmarking path is different",
        "test_max_autotune_decompose_k_compile_failure": "Subgraph choices compile eagerly at lowering on this path",
        "test_persistent_tma_epilogue_fusion_store_cache": "Epilogue fusion disabled in async pipelining",
        "test_max_autotune_mm_rebased_storage_offset_input": "get_inputs is not called on the pipelined path, so the benchmark inputs this test inspects are never built here",
        "test_max_autotune_negative_offset_layout": "test-only lowering patch, drops the benchmark inputs the pipelined path needs",
        # grouped_mm's input_gen_fns forces
        # return_multi_template=False, so do_autotuning() takes its
        # pipelined-only branch and returns None instead of timings,
        # crashing min(timings, ...). Pre-existing bug, not test-
        # specific -- hits any input_gen_fns op under
        # pipeline_max_autotune_gemm=True.
        "test_max_autotune_grouped_mm_large_input_tensor_int64_indexing": "grouped_mm's input_gen_fns forces return_multi_template=False, "
        "which do_autotuning's pipelined branch does not handle",
        "test_max_autotune_grouped_mm_large_input_tensor_tma_disabled": "grouped_mm's input_gen_fns forces return_multi_template=False, "
        "which do_autotuning's pipelined branch does not handle",
    }

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._async_config = config.patch(
            {
                "pipeline_max_autotune_gemm": True,
                "benchmark_template_fusion": False,
                "test_configs.max_mm_configs": 1,
            }
        )
        cls._async_config.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._async_config.__exit__(None, None, None)
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        AutotuneProcessPool._shutdown_for_inactivity = False
        test_name = self._testMethodName
        for skip_test_name in self.SKIP_TESTS:
            if skip_test_name in test_name or TEST_XPU or config.cpp_wrapper:
                self.skipTest(self.SKIP_TESTS[skip_test_name])

    def tearDown(self):
        super().tearDown()
        AutotuneProcessPool.shutdown_instance()
        AutotuneProcessPool._shutdown_for_inactivity = False
        # Clear the AsyncAutotuner cache to prevent test pollution
        AsyncAutotuner.choice_hash_to_future.clear()

    @config.patch(max_autotune_gemm=True)
    def test_async_autotuner_cache_same_inputs(self):
        M, K, N = 128, 64, 256
        M2, K2, N2 = 256, 128, 64

        def three_matmuls(a1, b1, a2, b2, a3, b3):
            return torch.mm(a1, b1), torch.mm(a2, b2), torch.mm(a3, b3)

        # Same shapes for first two matmuls
        a1 = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b1 = torch.randn(K, N, device=GPU_TYPE, dtype=torch.bfloat16)
        a2 = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b2 = torch.randn(K, N, device=GPU_TYPE, dtype=torch.bfloat16)

        # Different shapes for third matmul
        a3 = torch.randn(M2, K2, device=GPU_TYPE, dtype=torch.bfloat16)
        b3 = torch.randn(K2, N2, device=GPU_TYPE, dtype=torch.bfloat16)

        compiled_fn = torch.compile(three_matmuls)
        result = compiled_fn(a1, b1, a2, b2, a3, b3)

        # Verify correctness
        expected = three_matmuls(a1, b1, a2, b2, a3, b3)
        for r, e in zip(result, expected):
            torch.testing.assert_close(r, e, atol=1e-2, rtol=1e-2)

        # With max_mm_configs=1, we get 2 configs total (1 per unique shape)
        # First two matmuls share the same shape, third has different shape
        # 1 aten, 1 triton config
        cache_size = len(AsyncAutotuner.choice_hash_to_future)
        self.assertEqual(
            cache_size, 4, "Cache should have 2 entries (one per unique input shape)"
        )

    @patch(
        "torch._inductor.autotune_process.AUTOTUNE_POOL_INACTIVITY_TIMEOUT",
        2,
    )
    def test_autotune_process_pool_inactivity_shutdown(self):
        AutotuneProcessPool.shutdown_instance()
        AutotuneProcessPool._shutdown_for_inactivity = False

        pool_instance = AutotuneProcessPool.get_instance()
        pool_instance.warm_up()

        future = pool_instance.submit(simple_fn)
        result = future.result()
        self.assertEqual(result, 42)
        self.assertIsNotNone(pool_instance._pool)

        time.sleep(5)

        self.assertIsNone(pool_instance._pool)
        self.assertIsNone(pool_instance._timer)
        self.assertTrue(AutotuneProcessPool._shutdown_for_inactivity)

    @patch(
        "torch._inductor.autotune_process.AUTOTUNE_POOL_INACTIVITY_TIMEOUT",
        2,
    )
    def test_autotune_process_pool_inactivity_shutdown_warmup_only(self):
        """Test that the pool shuts down from inactivity even when only warmup is called."""
        AutotuneProcessPool.shutdown_instance()
        AutotuneProcessPool._shutdown_for_inactivity = False

        pool_instance = AutotuneProcessPool.get_instance()
        warmup_future = pool_instance.warm_up()
        warmup_future.result()

        self.assertIsNotNone(pool_instance._pool)

        time.sleep(5)

        self.assertIsNone(pool_instance._pool)
        self.assertIsNone(pool_instance._timer)
        self.assertTrue(AutotuneProcessPool._shutdown_for_inactivity)

    @patch(
        "torch._inductor.autotune_process.AUTOTUNE_POOL_INACTIVITY_TIMEOUT",
        2,
    )
    @config.patch(max_autotune=True)
    def test_compilation_after_inactivity(self):
        """Test that compilation after pool inactivity shutdown uses synchronous path."""

        # Reset state
        AutotuneProcessPool.shutdown_instance()
        AutotuneProcessPool._shutdown_for_inactivity = False
        AsyncAutotuner.choice_hash_to_future.clear()
        torch._dynamo.reset()

        # First compilation - should use pipelined path
        self.assertTrue(use_pipelined_autotuning())

        def matmul_fn(a, b):
            return torch.mm(a, b)

        a1 = torch.randn(64, 32, device=GPU_TYPE, dtype=torch.bfloat16)
        b1 = torch.randn(32, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        a2 = torch.randn(128, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        b2 = torch.randn(64, 128, device=GPU_TYPE, dtype=torch.bfloat16)

        compiled_fn = torch.compile(matmul_fn)
        compiled_fn(a1, b1)

        # Verify pipelined path was used (cache should have entries)
        cache_entries_after_first = len(AsyncAutotuner.choice_hash_to_future)
        self.assertGreater(cache_entries_after_first, 0)

        # Wait for inactivity shutdown
        time.sleep(5)

        self.assertTrue(AutotuneProcessPool._shutdown_for_inactivity)
        self.assertFalse(use_pipelined_autotuning())

        AsyncAutotuner.choice_hash_to_future.clear()
        torch._dynamo.reset()

        compiled_fn2 = torch.compile(matmul_fn)
        compiled_fn2(a2, b2)

        cache_entries_after_second = len(AsyncAutotuner.choice_hash_to_future)
        self.assertEqual(cache_entries_after_second, 0)

    @config.patch(max_autotune_gemm=True)
    def test_triton_error_precompilation_and_autotuning(self):
        """
        Test error handling when do_autotuning throws NoValidChoicesError
        for Triton choices. The fallback to extern kernels should still work.
        """

        def mock_do_autotuning(*args, **kwargs):
            raise NoValidChoicesError("Simulated: all Triton choices failed")

        a = torch.randn(64, 32, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(32, 64, device=GPU_TYPE, dtype=torch.bfloat16)

        def mm_func(a, b, epilogue):
            if epilogue:
                return torch.mm(a, b) + 1.0
            else:
                return torch.mm(a, b)

        def test_aten_chosen():
            for epilogue in (True, False):
                torch._dynamo.reset()
                compiled_fn = torch.compile(mm_func)
                out, code = run_and_get_code(compiled_fn, a, b, epilogue)
                FileCheck().check_not("triton_tem").run(code[0])

        with mock.patch.object(
            AlgorithmSelectorCache, "do_autotuning", mock_do_autotuning
        ):
            test_aten_chosen()

        original_start = AsyncAutotuner.start
        bmreq = _TestBenchmarkRequest(
            exc=RuntimeError("Simulated benchmark failure in subprocess")
        )
        bmreq.module_cache_key = ""

        def mock_start(choices, inputs_key):
            for choice in choices:
                if isinstance(choice, TritonTemplateCaller):
                    choice.bmreq = bmreq
            return original_start(choices, inputs_key)

        with mock.patch.object(AsyncAutotuner, "start", mock_start):
            test_aten_chosen()


for _async_test_name in unittest.defaultTestLoader.getTestCaseNames(
    TestMaxAutotuneAsyncPipelined
):
    _async_test = getattr(TestMaxAutotuneAsyncPipelined, _async_test_name)
    if getattr(_async_test, "__unittest_skip__", False):
        continue
    for _skip_name, _skip_reason in TestMaxAutotuneAsyncPipelined.SKIP_TESTS.items():
        if _skip_name in _async_test_name or TEST_XPU:
            setattr(
                TestMaxAutotuneAsyncPipelined,
                _async_test_name,
                _static_skip_if(lambda: True, _skip_reason)(_async_test),
            )
            break
    else:
        setattr(
            TestMaxAutotuneAsyncPipelined,
            _async_test_name,
            _static_skip_if(
                lambda: config.cpp_wrapper,
                next(iter(TestMaxAutotuneAsyncPipelined.SKIP_TESTS.values())),
            )(_async_test),
        )


@unittest.skipUnless(
    running_on_tdm_device(),
    "requires gfx1250/gfx1250-strict with ROCm 7.14+ and TDM-capable Triton",
)
@instantiate_parametrized_tests
class TestTDMEndToEnd(TestCase):
    def _compile_and_get_code(self, fn, *args):
        with config.patch(
            {
                "max_autotune": True,
                "triton.enable_persistent_tma_matmul": True,
                "test_configs.autotune_choice_name_regex": "mm_persistent_tdm",
            }
        ):
            return run_and_get_code(torch.compile(fn), *args)

    def _compile_generic_and_get_code(self, fn, *args):
        with config.patch(
            {
                "triton.use_tensor_descriptor": True,
                "assume_aligned_inputs": True,
            }
        ):
            return run_and_get_code(torch.compile(fn), *args)

    def test_tdm_dense_mm_correctness_and_selection(self):
        def fn(a, b):
            return torch.mm(a, b)

        a = torch.randn(256, 256, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(256, 256, device=GPU_TYPE, dtype=torch.float16)
        result, code = self._compile_and_get_code(fn, a, b)
        joined = "\n".join(code)
        self.assertIn("make_tensor_descriptor", joined)
        self.assertIn("load_tensor_descriptor", joined)
        torch.testing.assert_close(result, fn(a, b), atol=2e-2, rtol=2e-2)

    def test_tdm_padded_tail_mm_correctness_and_selection(self):
        # The operand gate admits a logical extent that is not a 16-byte
        # multiple, because Triton's descriptor contract constrains the
        # descriptor's block extent rather than the tensor's logical shape.
        # The block then overhangs the logical tail, so this checks that the
        # out-of-bounds region does not corrupt the result.
        def fn(a, b):
            return torch.mm(a, b)

        # a is a K-tail slice of a 128-wide buffer: logical K=65, row stride 128.
        a = torch.randn(256, 128, device=GPU_TYPE, dtype=torch.float16)[:, :65]
        b = torch.randn(65, 256, device=GPU_TYPE, dtype=torch.float16)
        self.assertEqual(a.stride(), (128, 1))

        result, code = self._compile_and_get_code(fn, a, b)
        joined = "\n".join(code)
        self.assertIn("make_tensor_descriptor", joined)
        self.assertIn("load_tensor_descriptor", joined)
        torch.testing.assert_close(result, fn(a, b), atol=2e-2, rtol=2e-2)

    def test_tdm_addmm_bias_correctness_and_selection(self):
        def fn(bias, a, b):
            return torch.addmm(bias, a, b)

        bias = torch.randn(256, device=GPU_TYPE, dtype=torch.float16)
        a = torch.randn(256, 256, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(256, 256, device=GPU_TYPE, dtype=torch.float16)
        result, code = self._compile_and_get_code(fn, bias, a, b)
        joined = "\n".join(code)
        self.assertIn("make_tensor_descriptor", joined)
        self.assertIn("load_tensor_descriptor", joined)
        torch.testing.assert_close(result, fn(bias, a, b), atol=2e-2, rtol=2e-2)

    def test_tdm_generic_pointwise_correctness_and_selection(self):
        def fn(x, y):
            return x + y

        x = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.float16)
        y = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.float16)
        result, code = self._compile_generic_and_get_code(fn, x, y)
        self.assertIn("tl.make_tensor_descriptor(in_ptr", "\n".join(code))
        torch.testing.assert_close(result, fn(x, y), atol=1e-3, rtol=1e-3)

    def test_tdm_generic_reduction_correctness_and_selection(self):
        def fn(x):
            return x.sum(dim=1)

        x = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.float32)
        result, code = self._compile_generic_and_get_code(fn, x)
        self.assertIn("tl.make_tensor_descriptor(in_ptr", "\n".join(code))
        torch.testing.assert_close(result, fn(x), atol=1e-3, rtol=1e-3)

    def test_tdm_generic_reduction_loop_partial_tail(self):
        # The 1024-wide case above stays persistent: the inner-reduction
        # threshold admits it whole, so it never builds a reduction loop.
        # A wider, non-power-of-two extent forces a multi-iteration loop whose
        # final tile is partial, which is the descriptor-reuse and
        # changing-offset path the persistent form never reaches.
        def fn(x):
            return x.sum(dim=1)

        x = torch.randn(512, 1500, device=GPU_TYPE, dtype=torch.float32)
        result, code = self._compile_generic_and_get_code(fn, x)
        joined = "\n".join(code)
        # triton_red_* is the looping reduction; triton_per_* is persistent.
        self.assertIn("triton_red_", joined)
        self.assertIn("tl.make_tensor_descriptor(in_ptr", joined)
        torch.testing.assert_close(result, fn(x), atol=1e-3, rtol=1e-3)

    @parametrize(
        "dtype,tol",
        (
            (torch.float16, 1e-3),
            (torch.bfloat16, 1e-2),
            (torch.float32, 1e-4),
        ),
    )
    def test_tdm_generic_pointwise_supported_dtypes(self, dtype, tol):
        # Every dtype in _TDM_SUPPORTED_DTYPES, on the same aligned shape the
        # baseline pointwise case already selects descriptors for.
        def fn(x, y):
            return x + y

        x = torch.randn(1024, 1024, device=GPU_TYPE, dtype=dtype)
        y = torch.randn(1024, 1024, device=GPU_TYPE, dtype=dtype)
        result, code = self._compile_generic_and_get_code(fn, x, y)
        self.assertIn("tl.make_tensor_descriptor(in_ptr", "\n".join(code))
        torch.testing.assert_close(result, fn(x, y), atol=tol, rtol=tol)

    @parametrize("rows,cols", ((1024, 1000), (1000, 1024), (1000, 1000)))
    def test_tdm_generic_pointwise_tail_shapes(self, rows, cols):
        # Extents that are not tile multiples exercise the descriptor's
        # out-of-bounds handling. Whether TDM is selected for a given tail is a
        # policy outcome rather than a contract, so this asserts numerics;
        # qualification records the selection actually observed.
        def fn(x, y):
            return x * y + 1

        x = torch.randn(rows, cols, device=GPU_TYPE, dtype=torch.float16)
        y = torch.randn(rows, cols, device=GPU_TYPE, dtype=torch.float16)
        result, _ = self._compile_generic_and_get_code(fn, x, y)
        torch.testing.assert_close(result, fn(x, y), atol=1e-3, rtol=1e-3)

    def test_tdm_generic_aligned_view_correctness_and_selection(self):
        # A leading row slice keeps unit innermost stride and 16-byte alignment,
        # so it stays descriptor-eligible.
        def fn(x):
            return x + 1

        view = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.float16)[:512]
        result, code = self._compile_generic_and_get_code(fn, view)
        self.assertIn("tl.make_tensor_descriptor(in_ptr", "\n".join(code))
        torch.testing.assert_close(result, fn(view), atol=1e-3, rtol=1e-3)

    def test_tdm_generic_unsuitable_layout_falls_back(self):
        # Descriptor construction sorts dimensions by stride before validation,
        # and transpose_discontiguous_tensor_descriptor is on by default, so a
        # plain .t() normalizes back to a unit innermost stride and stays
        # descriptor-eligible. A stepped column slice keeps its stride order
        # through that sort, so this input genuinely fails the unit
        # innermost-stride rule and must take the fallback.
        def fn(x):
            return x + 1

        strided = torch.randn(1024, 1024, device=GPU_TYPE, dtype=torch.float16)[:, ::2]
        self.assertEqual(strided.stride(), (1024, 2))
        result, code = self._compile_generic_and_get_code(fn, strided)
        # Check the input pointer specifically: a descriptor for the contiguous
        # output stays legal, so requiring none anywhere would over-constrain.
        self.assertNotIn("tl.make_tensor_descriptor(in_ptr", "\n".join(code))
        torch.testing.assert_close(result, fn(strided), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    from torch._inductor.utils import is_big_gpu

    # Set env to make it work in CI.
    if HAS_GPU and HAS_CPU and is_big_gpu():
        run_tests()
