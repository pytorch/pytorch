# Owner(s): ["module: inductor"]
import contextlib
import functools
import gc
import itertools
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
import uuid
import zipfile
from unittest import skip
from unittest.mock import patch

import sympy

import torch
import torch._export
import torch._inductor
import torch._inductor.config
import torch.nn as nn
from torch._dynamo import config as dynamo_config
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.testing import rand_strided, same
from torch._dynamo.utils import counters
from torch._export.passes import ReplaceViewOpsWithViewCopyOpsPass
from torch._inductor import config
from torch._inductor.codecache import WritableTempFile
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch._inductor.codegen.cpp_wrapper_cpu_array_ref import CppWrapperCpuArrayRef
from torch._inductor.codegen.wrapper import (
    EnterKernelProfileScopeLine,
    ExitKernelProfileScopeLine,
    MemoryPlanningLine,
    PythonWrapperCodegen,
    SymbolicCallArg,
)
from torch._inductor.cpp_builder import normalize_path_separator
from torch._inductor.graph import GraphLowering
from torch._inductor.package import package_aoti
from torch._inductor.runtime.hints import HeuristicType
from torch._inductor.runtime.runtime_utils import cache_dir
from torch._inductor.runtime.static_triton_launcher import (
    _AMDHSA_STATIC_LDS,
    _hsaco_static_lds,
    _uses_static_amd_lds,
    hip_kernel_uses_static_lds,
)
from torch._inductor.select_algorithm import TritonTemplate
from torch._inductor.test_case import TestCase
from torch._inductor.utils import (
    get_code,
    IndentedBuffer,
    is_big_gpu,
    maybe_aoti_standalone_config,
    run_and_get_cpp_code,
)
from torch._inductor.virtualized import V
from torch._library import capture_triton
from torch._utils_internal import full_aoti_runtime_assert
from torch.export import Dim, export
from torch.export.pt2_archive._package import load_pt2
from torch.nn.attention import (
    activate_flash_attention_impl,
    restore_flash_attention_impl,
)
from torch.testing import FileCheck
from torch.testing._internal import common_utils
from torch.testing._internal.common_cuda import (
    CDNA2OrLater,
    PLATFORM_SUPPORTS_BF16,
    PLATFORM_SUPPORTS_FLASH_ATTENTION,
    PLATFORM_SUPPORTS_FP8,
    PLATFORM_SUPPORTS_FP8_GROUPED_GEMM,
    PLATFORM_SUPPORTS_MEM_EFF_ATTENTION,
    RDNA3OrLater,
    requires_triton_ptxas_compat,
    SM90OrLater,
    tf32_on_and_off,
)
from torch.testing._internal.common_device_type import (
    _has_sufficient_memory,
    e4m3_type,
    e5m2_type,
    skipCUDAIf,
)
from torch.testing._internal.common_dtype import (
    highest_precision_complex,
    highest_precision_float,
)
from torch.testing._internal.common_quantization import (
    _group_quantize_tensor,
    skip_if_no_torchvision,
    skipIfNoFBGEMM,
)
from torch.testing._internal.common_utils import (
    decorateIf,
    DeterministicGuard,
    get_cycles_per_ms,
    HardwareClassification,
    IS_CI,
    IS_FBCODE,
    IS_LINUX,
    IS_MACOS,
    IS_WINDOWS,
    IS_X86,
    parametrize,
    random_matrix_with_scaled_reduction_dim,
    runOnRocm,
    set_cwd,
    skipIfCachingAllocatorDisabled,
    skipIfCppFakeTensor,
    skipIfRocmWindows,
    skipIfWindowsXPU,
    skipIfXpu,
    TEST_MPS,
    TEST_WITH_ROCM,
    TEST_XPU,
    xfailIfROCm,
)
from torch.testing._internal.common_xpu import PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU
from torch.testing._internal.custom_tensor import CustomTensorPlainOut
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU,
    HAS_XPU_AND_TRITON,
    IS_BIG_GPU,
    skipIfMsvcCl,
)
from torch.testing._internal.logging_utils import LoggingTestCase, make_logging_test
from torch.testing._internal.triton_utils import requires_gpu
from torch.utils import _pytree as pytree
from torch.utils._triton import (
    has_triton_cuda_tma_device,
    has_triton_experimental_host_tma,
    has_triton_tensor_descriptor_host_tma,
)


requires_cuda_tma = unittest.skipIf(
    GPU_TYPE == "cuda" and not has_triton_cuda_tma_device(),
    "requires CUDA TMA device support",
)


f8_msg = "FP8 is only supported on H100+, SM 8.9 and MI300+, XPU and CPU devices"


@contextlib.contextmanager
def caching_allocator_disabled():
    if GPU_TYPE == "cuda":
        from torch.cuda import (
            caching_allocator_disabled as _cuda_caching_allocator_disabled,
        )

        with _cuda_caching_allocator_disabled():
            yield
    else:
        yield


def requires_autotune_at_compile_time(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if config.triton.autotune_at_compile_time is False:
            raise unittest.SkipTest("requires triton.autotune_at_compile_time=True")
        return fn(self, *args, **kwargs)

    return wrapper


@contextlib.contextmanager
def use_fa3():
    try:
        activate_flash_attention_impl("FA3")
    except (ModuleNotFoundError, RuntimeError) as err:
        raise unittest.SkipTest(
            "FA3 backend not available (flash_attn_interface missing)"
        ) from err
    try:
        yield
    finally:
        restore_flash_attention_impl()


if HAS_GPU:
    import triton  # @manual
    from triton import language as tl

    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch.testing._internal.triton_utils import (
        add_kernel,
        add_kernel_2d_autotuned,
        add_kernel_autotuned,
        add_kernel_autotuned_weird_param_order,
        add_kernel_on_device_tma_new_api,
        add_kernel_on_device_tma_old_api,
        add_kernel_with_boolean_param,
        add_kernel_with_none_param_and_equal_to_1_arg,
        add_kernel_with_optional_param,
        add_kernel_with_scaling,
        add_kernel_with_tma_1d_new_api,
        add_kernel_with_tma_1d_old_api,
        add_kernel_with_tma_2d_new_api,
        add_kernel_with_tma_2d_old_api,
        create_tensor_descriptor_shim,
        double_strided_kernel,
        masked_add_kernel_with_bool_tensor,
        mul2_inplace_kernel,
        strange_config_matmul_kernel,
        sub_kernel_autotuned,
    )

if IS_WINDOWS and IS_CI:
    sys.stderr.write(
        "Windows CI does not have necessary dependencies for test_torchinductor yet\n"
    )
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires sympy/functorch/filelock")

try:
    try:
        from .test_aot_inductor_utils import (
            AOTIRunnerUtil,
            check_model,
            check_model_with_multiple_inputs,
            code_check_count,
        )
        from .test_control_flow import (
            CondModels,
            prepend_counters,
            prepend_predicates,
            SwitchModels,
            WhileLoopModels,
        )
        from .test_torchinductor import (
            copy_tests,
            requires_multigpu,
            skip_if_device,
            skip_if_lite_mode,
            TestFailure,
        )
    except ImportError:
        from test_aot_inductor_utils import (  # @manual=fbcode//caffe2/test/inductor:aot_inductor_utils-library
            AOTIRunnerUtil,
            check_model,
            check_model_with_multiple_inputs,
            code_check_count,
        )
        from test_control_flow import (  # @manual=fbcode//caffe2/test/inductor:control_flow-library
            CondModels,
            prepend_counters,
            prepend_predicates,
            SwitchModels,
            WhileLoopModels,
        )
        from test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
            copy_tests,
            requires_multigpu,
            skip_if_device,
            skip_if_lite_mode,
            TestFailure,
        )
except (unittest.SkipTest, ImportError):
    if __name__ == "__main__":
        sys.exit(0)
    raise


def get_module_ext_type():
    if IS_WINDOWS:
        return "pyd"
    else:
        return "so"


INT64_LITERAL_SUFFIX = "LL" if IS_MACOS or IS_WINDOWS else "L"


def get_triton_grid_info(kernel, total_elements, src_code):
    expected_grids = [
        triton.cdiv(
            total_elements, cfg.kwargs["BLOCK_SIZE_M"] * cfg.kwargs["BLOCK_SIZE_N"]
        )
        for cfg in kernel.configs
    ]
    grid_match = re.search(rf"uint32_t grid_0 = (\d+){INT64_LITERAL_SUFFIX};", src_code)
    if grid_match:
        return int(grid_match.group(1)), expected_grids
    else:
        return None, expected_grids


# copy_tests() only copies test_* methods onto the concrete device classes, so
# helpers shared by the bmm_shared_a tests have to live at module level.
def _skip_unless_bmm_shared_a_runnable(test):
    # The template is only offered under max-autotune on Triton-capable accelerators.
    if test.device != GPU_TYPE:
        raise unittest.SkipTest("requires an accelerator")
    if not IS_BIG_GPU:
        raise unittest.SkipTest("requires modern GPU to run max-autotune")


def _bmm_shared_a_model():
    class Model(torch.nn.Module):
        def forward(self, a, b):
            # Broadcasting a over the batch is what gives mat1 the zero batch
            # stride the template keys on.
            return torch.bmm(a.expand(b.shape[0], -1, -1), b)

    return Model()


def _record_bmm_shared_a_choices(example_inputs, model=None, **config_overrides):
    """Compile through AOTI and return the configs offered to the autotuner.

    Which candidate ultimately wins is a timing outcome and not stable enough to
    assert on; whether the template was offered at all is the behaviour the
    eligibility rules actually control.
    """
    offered = []
    maybe_append_choice = TritonTemplate.maybe_append_choice

    def record(template, choices, **kwargs):
        if template.name == "bmm_shared_a":
            offered.append(kwargs)
        return maybe_append_choice(template, choices, **kwargs)

    patches = {"max_autotune": True, "bmm_shared_a": True, **config_overrides}
    with (
        patch.object(TritonTemplate, "maybe_append_choice", record),
        config.patch(patches),
        torch.no_grad(),
    ):
        torch._dynamo.reset()
        torch._export.aot_compile(
            model if model is not None else _bmm_shared_a_model(), example_inputs
        )
    return offered


def _check_model_keeping_device_asserts_unlaunched(
    test, model, example_inputs, patches=None
):
    # Compile-time autotuning runs kernels on generated tensors: zeros for
    # integers, random values for floats. Each model checks on device something
    # that those tensors fail and the real inputs pass, so launching its kernel
    # there would trip a device-side assert. Returns the kernels that kept their
    # first config instead.
    if test.device != GPU_TYPE or test.device == "mps":
        raise unittest.SkipTest("requires triton")
    from torch._inductor.codegen.multi_kernel import MultiKernelCall

    kept = []

    def keep(cls):
        use_first_config = cls.use_first_config

        def spy(kernel, stream):
            kept.append(kernel)
            return use_first_config(kernel, stream)

        return patch.object(cls, "use_first_config", new=spy)

    patches = {**(patches or {}), "triton.autotune_at_compile_time": None}
    with config.patch(patches), keep(CachingAutotuner), keep(MultiKernelCall):
        test.check_model(model, example_inputs, atol=1e-4, rtol=1e-4)
    return kept


def _gather_one_past_the_end_on_zeros(device):
    # On zeros, no 7 is found and the gather reads positions one past the end.
    class Model(torch.nn.Module):
        def forward(self, x, ids):
            counts = (ids == 7).cumsum(0)
            nth = torch.arange(4, device=x.device).unsqueeze(1)
            return x[(counts <= nth).sum(1)].sum(-1)

    ids = torch.zeros(16, dtype=torch.int64, device=device)
    ids[[2, 5, 9, 11]] = 7
    return Model(), (torch.randn(16, 4096, device=device), ids)


def _batched_gather_one_past_the_end_on_zeros(device):
    # The same count over a batch, from a bool mask, with torch.gather.
    class Model(torch.nn.Module):
        def forward(self, hidden, mask):
            counts = mask.cumsum(1)
            nth = torch.arange(2, device=hidden.device).view(1, 2, 1)
            positions = (counts.unsqueeze(1) <= nth).sum(-1)
            index = positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
            return hidden.gather(1, index)

    mask = torch.zeros(2, 21, dtype=torch.bool, device=device)
    mask[0, [5, 7]] = mask[1, [10, 11]] = True
    return Model(), (torch.randn(2, 21, 64, device=device), mask)


def profiled_ivalue_kinds(code, kernel_name):
    """The kinds of IValue recorded for the profiled kernel whose recorded name
    matches kernel_name, in recorded order: "tensor" for a real tensor handle
    and "scalar" for the placeholder that stands in for a non-tensor argument.

    kernel_name is matched against the whole recorded name so a fused Triton
    kernel over the same op cannot be picked up by mistake. Reading the IValue
    vector rather than the individual conversions pins down the order as well
    as the count."""
    record = re.search(
        rf'RAIIAtenRecordFunctionHandle \w+\("{kernel_name}", nullptr, (\w+)\);', code
    )
    if record is None:
        raise AssertionError(f"no profiled record function for {kernel_name}")
    vector = re.search(
        rf"std::vector<C10IValueHandle> {record.group(1)}\(\{{(.*?)\}}\)", code
    )
    if vector is None:
        raise AssertionError(f"no profiling IValue vector for {kernel_name}")
    return [
        "scalar" if "_scalar_" in entry else "tensor"
        for entry in vector.group(1).split(",")
    ]


_requires_non_mps_gpu = skip_if_device(
    lambda device: device != GPU_TYPE or device == "mps", "requires GPU"
)
_skip_cpu_triton_backend = skip_if_device(
    lambda device: device == "cpu",
    "using triton backend only is not supported on CPU",
)


def _run_capturing_stderr(fn):
    """Calls fn and returns its result with what the call wrote to fd 2."""
    original_stderr_fd = os.dup(2)
    with tempfile.TemporaryFile(mode="w+") as captured_stderr:
        try:
            os.dup2(captured_stderr.fileno(), 2)
            result = fn()
        finally:
            os.dup2(original_stderr_fd, 2)
            os.close(original_stderr_fd)
        captured_stderr.seek(0)
        return result, captured_stderr.read()


def _load_package_capturing_stderr(package_path):
    return _run_capturing_stderr(
        lambda: torch._inductor.aoti_load_package(package_path)
    )


def _compile_model_with_constants(device):
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(1025, 1025)

        def forward(self, x):
            return self.linear(x)

    example_inputs = (torch.randn(2, 1025, device=device),)
    model = Model().to(device)
    with config.patch({"always_keep_tensor_constants": True}):
        package_path = AOTIRunnerUtil.compile(model, example_inputs)
    return model, example_inputs, package_path


def run_profiled(fn):
    """Runs fn under the profiler; returns its result and whether it launched
    a CUDA graph."""
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        result = fn()
    launch_names = ("cudaGraphLaunch", "hipGraphLaunch")
    launched = any(n in e.name for e in prof.events() for n in launch_names)
    return result, launched


class AOTInductorTestsTemplate:
    @common_utils.decorateIf(
        skip_if_device(
            lambda device: device == "cpu" and IS_MACOS,
            "max_autotune not supported on macos",
        ),
        lambda p: p["max_autotune"],
    )
    @common_utils.parametrize("embed_kernel_binary", [False, True])
    @common_utils.parametrize("max_autotune", [False, True])
    def test_simple(self, embed_kernel_binary, max_autotune):
        if self.device == "cpu" and IS_MACOS and max_autotune:
            raise unittest.SkipTest("max_autotune not supported on macos")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model()
        with config.patch(
            {
                "aot_inductor.embed_kernel_binary": embed_kernel_binary,
                "max_autotune": max_autotune,
            }
        ):
            self.check_model(model, example_inputs)

            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            if self.device == "mps":
                FileCheck().check("aoti_torch_mps_get_kernel_function(").run(code)
            elif self.device == GPU_TYPE:
                FileCheck().check("launchKernel(").run(code)
                if config.aot_inductor.embed_kernel_binary:
                    # Not expect to see launchKernel("CUBIN_FILE_NAME"
                    FileCheck().check_not('launchKernel("').run(code)

        if self.use_minimal_arrayref_interface:
            self.code_check_count(
                model, example_inputs, "AOTInductorModelRunMinimalArrayrefInterface(", 1
            )

    def test_invoke_subgraph_nested_region(self):
        # Two call sites, so the region is not single-use: it has to be emitted twice
        # and each copy scoped, and it survives inlining on its own merits rather than
        # only because of the config patch below.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cos(gn(x * 2)) + gn(x * 3)

        with torch._dynamo.config.patch(
            enable_invoke_subgraph_regional_compile=True,
            inline_single_use_invoke_subgraph=False,
        ):

            @torch.compiler.nested_compile_region
            def gn(x):
                return torch.sin(x) + 1

            example_inputs = (torch.randn(8, 8, device=self.device),)
            model = Model()
            # check_model covers the round trip including dlopen; the FileCheck pins
            # that the region reached codegen_invoke_subgraph, which a correctness-only
            # assertion would keep passing without.
            self.check_model(model, example_inputs)
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            FileCheck().check_count("// subgraph: ", 2).run(code)

    @skip_if_lite_mode("the region patch would match the ambient config")
    def test_invoke_subgraph_nested_region_config(self):
        # Same, but the region carries a per-region Inductor config patch, so
        # the config.patch in CppWrapperCpu.codegen_subgraph is on the path too.
        # fallback_by_default routes the region's ops to the proxy executor
        # while the parent keeps its normal lowering.
        from torch._higher_order_ops.invoke_subgraph import (
            get_invoke_subgraph_compile_options,
        )

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cos(gn(x * 2))

        with torch._dynamo.config.patch(
            enable_invoke_subgraph_regional_compile=True,
            inline_single_use_invoke_subgraph=False,
        ):
            opts = get_invoke_subgraph_compile_options(
                fw_inductor_config_patches={"fallback_by_default": True}
            )

            @torch.compiler.nested_compile_region(options=opts)
            def gn(x):
                return torch.sin(x) + 1

            example_inputs = (torch.randn(8, 8, device=self.device),)
            self.check_model(Model(), example_inputs)

    @skip_if_device(
        lambda device: device not in ["cuda", "xpu"], "requires CUDA/HIP/XPU"
    )
    @skipIfXpu(msg="https://github.com/intel/torch-xpu-ops/issues/5483")
    @common_utils.parametrize("embed_kernel_binary", [False, True])
    def test_loaded_modules_tracking(self, embed_kernel_binary):
        # Verify that AOTI codegen on CUDA/HIP passes &kernels_.loaded_modules_
        # to loadKernel so CUmodule handles are tracked and unloaded on
        # destruction, preventing GPU code object leaks.
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("requires CUDA/HIP/XPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model().to(self.device)
        with config.patch({"aot_inductor.embed_kernel_binary": embed_kernel_binary}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            FileCheck().check("&kernels_.loaded_modules_").run(code)

    @_requires_non_mps_gpu
    def test_triton_kernel_bool_param(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x):
                out = torch.zeros_like(x)
                add_kernel_with_boolean_param[1,](
                    in_ptr0=x,
                    in_ptr1=x,
                    out_ptr=out,
                    n_elements=x.numel(),
                    add_xy=True,
                    BLOCK_SIZE=1,
                )
                return out

        inputs = (torch.randn(4, device=self.device),)
        self.check_model(Model(), inputs)

    @_requires_non_mps_gpu
    def test_triton_kernel_lite_mode(self):
        # A user-defined Triton kernel (a triton_kernel_wrapper_functional HOP) compiled
        # under AOTInductor all-fallback / lite mode. Previously the HOP was forced to the
        # AOT ProxyExecutor -- which only serializes OpOverload targets -- and failed. It
        # is now decomposed to its mutation form in lite mode (compile_fx runs the
        # decomposition even with post-grad passes off) and compiled as a
        # UserDefinedTritonKernel into the AOT artifact.
        #
        # use_post_grad_passes=False is as load bearing as fallback_by_default: with
        # post-grad passes on, post_grad_passes decomposes the functional HOP itself and
        # the graph takes the same path with or without this change.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.zeros_like(x)
                n_elements = out.numel()
                add_kernel[(n_elements,)](x, y, out, n_elements, BLOCK_SIZE=16)
                return out

        inputs = (
            torch.randn(64, device=self.device),
            torch.randn(64, device=self.device),
        )
        model = Model()
        with config.patch({"fallback_by_default": True, "use_post_grad_passes": False}):
            self.check_model(model, inputs)

            # The kernel is compiled into the artifact and launched, rather than
            # dispatched through the proxy executor.
            _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, model, inputs)
            FileCheck().check("launchKernel(").run(code)

    @_requires_non_mps_gpu
    def test_triton_kernel_bool_tensor_arg(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y, mask):
                out = torch.zeros_like(x)
                n = x.numel()
                masked_add_kernel_with_bool_tensor[(n,)](
                    in_ptr0=x,
                    in_ptr1=y,
                    mask_ptr=mask,
                    out_ptr=out,
                    n_elements=n,
                    BLOCK_SIZE=1024,
                )
                return out

        n = 128
        x = torch.randn(n, device=self.device)
        y = torch.randn(n, device=self.device)
        mask = torch.arange(n, device=self.device) < n // 2
        inputs = (x, y, mask)
        self.check_model(Model(), inputs)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps", "requires GPU_TYPE"
    )
    @unittest.skipIf(
        IS_FBCODE,
        "toolchain doesn't support ptx to fatbin",
    )
    # Skip embed_kernel_binary == True for now as it shows random
    # failure on CI
    @common_utils.parametrize("embed_kernel_binary", [False])
    @requires_triton_ptxas_compat
    def test_simple_multi_arch(self, embed_kernel_binary):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU_TYPE")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 16)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 16, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model()
        with config.patch(
            {
                "aot_inductor.embed_kernel_binary": embed_kernel_binary,
                "aot_inductor.emit_multi_arch_kernel": True,
            }
        ):
            self.check_model(model, example_inputs)
            if not embed_kernel_binary:
                _, code = run_and_get_cpp_code(
                    AOTIRunnerUtil.compile, model, example_inputs
                )
                file_extension = (
                    ".spv"
                    if self.device == "xpu"
                    else (".hsaco" if torch.version.hip else ".fatbin")
                )
                FileCheck().check(file_extension).run(code)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @runOnRocm
    def test_triton_mm_multi_arch(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        example_inputs = (
            torch.randn(512, 512, device=self.device),
            torch.randn(512, 512, device=self.device),
        )
        # ROCm's clang has more to accept in the IR of a matmul template than
        # in a pointwise kernel's, such as the alias scopes of its LDS loads.
        _, code = run_and_get_cpp_code(
            self.check_model,
            Model(),
            example_inputs,
            options={
                "aot_inductor.emit_multi_arch_kernel": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
            atol=1e-3,
            rtol=1e-3,
        )
        # A single-arch kernel is a .hsaco file too.
        FileCheck().check("_multiarch.hsaco").run(code)

    def test_small_constant(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"always_keep_tensor_constants": True}):
            self.check_model(Model().to(self.device), example_inputs)

    @unittest.skipIf(
        not HAS_GPU or GPU_TYPE != "cuda",
        "Pinned async constant copy is CUDA/ROCm-only",
    )
    @patch.dict(
        os.environ,
        {
            "AOTI_COPY_USE_PINNED_ASYNC": "1",
            "AOTI_COPY_STAGE_BUFFER_BYTES": "1024",
        },
    )
    def test_small_constant_pinned_async_copy(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"always_keep_tensor_constants": True}):
            self.check_model(Model().to(self.device), example_inputs)

    @skip_if_device(lambda device: device != "cuda", "requires CUDA")
    @unittest.skipIf(
        not HAS_GPU or GPU_TYPE != "cuda" or TEST_WITH_ROCM,
        "Pinned async constant copy is CUDA-only",
    )
    @patch.dict(
        os.environ,
        {
            "AOTI_COPY_USE_PINNED_ASYNC": "1",
            "AOTI_COPY_STAGE_BUFFER_BYTES": "4194304",
            "AOTI_COPY_STAGE_CPU_THREADS": "2",
            "AOTI_LOG_LOADING": "1",
        },
    )
    def test_constants_pinned_async_parallel_copy_tasks(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # The two 1 MiB weights are separate tasks; the larger weight
                # crosses a 4 MiB staging boundary and is split further.
                self.small1 = torch.nn.Linear(512, 512, bias=False)
                self.small2 = torch.nn.Linear(512, 512, bias=False)
                self.linear = torch.nn.Linear(1025, 1025)

            def forward(self, x, small):
                return self.linear(x), self.small1(small) + self.small2(small)

        example_inputs = (
            torch.randn(2, 1025, device=self.device),
            torch.randn(2, 512, device=self.device),
        )
        model = Model().to(self.device)
        with config.patch(
            {
                "always_keep_tensor_constants": True,
                "aot_inductor.force_mmap_weights": True,
            }
        ):
            package_path = AOTIRunnerUtil.compile(model, example_inputs)

        optimized, loading_log = _load_package_capturing_stderr(package_path)

        # Only ROCm copies on libtorch's stream; CUDA keeps one per model .so.
        self.assertIn("created shared H2D stream", loading_log)
        self.assertIn("copy_tasks=1 cpu_copy_threads=2", loading_log)
        self.assertRegex(
            loading_log, r"completed \d+ bytes in 2 H2D submissions using 2"
        )
        parallel_tasks = re.search(
            r"(\d+) staging window\(s\) copied in parallel as (\d+) task\(s\)",
            loading_log,
        )
        self.assertIsNotNone(parallel_tasks)
        parallel_windows = int(parallel_tasks.group(1))
        task_count = int(parallel_tasks.group(2))
        # The large weight fills a window and exceeds the 2 MiB parallel-copy
        # threshold regardless of constant emission order.
        self.assertGreaterEqual(parallel_windows, 1)
        self.assertGreater(task_count, parallel_windows)
        self.assertEqual(optimized(*example_inputs), model(*example_inputs))

    @unittest.skipIf(
        not TEST_WITH_ROCM, "Pinned async constant copy is default-on only on ROCm"
    )
    @patch.dict(os.environ, {"AOTI_LOG_LOADING": "1"})
    def test_constants_pinned_async_copy_default_on_rocm(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires a ROCm GPU")
        os.environ.pop("AOTI_COPY_USE_PINNED_ASYNC", None)
        model, example_inputs, package_path = _compile_model_with_constants(self.device)

        # Each load extracts the package to a new directory and dlopens a
        # separate copy of the .so.
        optimized, load_log = _load_package_capturing_stderr(package_path)
        self.assertEqual(optimized(*example_inputs), model(*example_inputs))
        _, other_load_log = _load_package_capturing_stderr(package_path)
        new_weights = {
            fqn: torch.randn_like(tensor, device="cpu")
            for fqn, tensor in model.state_dict().items()
        }
        _, update_log = _run_capturing_stderr(
            lambda: optimized.load_constants(
                new_weights, check_full_update=True, allow_h2d_copy=True
            )
        )
        model.load_state_dict(new_weights)

        self.assertIn("PinnedStagingPool: allocated", load_log)
        self.assertIn("PinnedStagingPool: allocated", update_log)
        self.assertEqual(optimized(*example_inputs), model(*example_inputs))
        # Both loads and the constant update copy on libtorch's process-wide
        # stream, not on a stream per .so.
        streams = [
            re.findall(r"using process-wide H2D stream (\S+) for device", log)
            for log in (load_log, other_load_log, update_log)
        ]
        for found in streams:
            self.assertEqual(len(found), 1)
        self.assertEqual(len({found[0] for found in streams}), 1)
        for log in (load_log, other_load_log, update_log):
            self.assertNotIn("created shared H2D stream", log)

    @unittest.skipIf(
        not HAS_GPU or GPU_TYPE != "cuda",
        "Pinned async constant copy is CUDA/ROCm-only",
    )
    @skipIfRocmWindows(
        msg="the 10 s torch.cuda._sleep kernel never completes on the R9700 CI VMs, so "
        "load_constants blocks in hipEventSynchronize forever"
    )
    @patch.dict(os.environ, {"AOTI_COPY_USE_PINNED_ASYNC": "1"})
    def test_constants_pinned_async_update_waits_for_queued_run(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA or ROCm")
        model, example_inputs, package_path = _compile_model_with_constants(self.device)
        optimized = torch._inductor.aoti_load_package(package_path)
        expected = model(*example_inputs)
        new_weights = {
            fqn: torch.randn_like(tensor, device="cpu")
            for fqn, tensor in model.state_dict().items()
        }
        # The first run after loading waits on the host until its constant
        # folding setup has run on the GPU, so it would not stay queued behind
        # the sleep below. Run once first so that the run below only queues.
        self.assertEqual(optimized(*example_inputs), expected)
        torch.cuda.synchronize()

        # Hold the default stream so that the run below is still queued when
        # the in-place update starts copying; the copies must wait for it.
        torch.cuda._sleep(int(1000 * get_cycles_per_ms()))
        out = optimized(*example_inputs)
        optimized.load_constants(
            new_weights, check_full_update=True, allow_h2d_copy=True
        )
        self.assertEqual(out, expected)

        model.load_state_dict(new_weights)
        self.assertEqual(optimized(*example_inputs), model(*example_inputs))

    @unittest.skipIf(
        not TEST_WITH_ROCM, "Pinned async constant copy is default-on only on ROCm"
    )
    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_constants_pinned_async_copy_disabled_on_rocm(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires a ROCm GPU")
        model, example_inputs, package_path = _compile_model_with_constants(self.device)

        # AOTI_COPY_USE_PINNED_ASYNC is latched in a function-local static of an
        # inline function. Without -fvisibility=hidden, GCC emits it as a
        # STB_GNU_UNIQUE symbol that every model .so in the process shares, so
        # whichever test loaded a GPU model first already decided it. Load in a
        # fresh process where the env var is set before any model is loaded.
        with tempfile.TemporaryDirectory() as tmpdir:
            inputs_path = os.path.join(tmpdir, "inputs.pt")
            output_path = os.path.join(tmpdir, "output.pt")
            torch.save(example_inputs, inputs_path)
            script = f"""
import torch

optimized = torch._inductor.aoti_load_package({package_path!r})
torch.save(optimized(*torch.load({inputs_path!r})), {output_path!r})
"""
            env = dict(os.environ, AOTI_COPY_USE_PINNED_ASYNC="0", AOTI_LOG_LOADING="1")
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, env=env
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("load_constants: starting H2D copy", result.stderr)
            self.assertNotIn("PinnedStagingPool: allocated", result.stderr)
            self.assertEqual(torch.load(output_path), model(*example_inputs))

    def test_output_path_1(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        with config.patch("aot_inductor.output_path", "tmp_output_"):
            self.check_model(Model(), example_inputs)

    def test_output_path_2(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        model = Model().to(device=self.device)
        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        expected_path = normalize_path_separator(
            os.path.join(
                tempfile.mkdtemp(dir=cache_dir()), f"model.{get_module_ext_type()}"
            )
        )
        actual_path = AOTIRunnerUtil.legacy_compile(
            model, example_inputs, options={"aot_inductor.output_path": expected_path}
        )
        self.assertTrue(actual_path == expected_path)

    def test_empty_constant_folding(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.randn(4, 4, device=device)
                self.b = torch.randn(4, device=device)

            def forward(self, x):
                return torch.matmul(x, self.w) + self.b

        model = Model(self.device)
        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            so_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
            # We should have 1 input, 1 output, 2 constants for the model.
            FileCheck().check_count("AOTInductorModelBase(1,", 1).check_next(
                "1,"
            ).check_next("2,").run(code)

    def test_constant_folding(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(4, 4, device=device)
                self.b = torch.randn(4, device=device)

            def forward(self, x):
                w_transpose = torch.transpose(self.w_pre, 0, 1)
                w_relu = torch.nn.functional.relu(w_transpose)
                w = w_relu + self.b
                return torch.matmul(x, w)

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(Model(self.device), example_inputs)

    def test_constant_folding_lite_mode(self):
        # Both the constant-folding graph and the main graph call ops through
        # the proxy executor, which indexes into one serialized node list.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(4, 4, device=device)
                self.b = torch.randn(4, device=device)

            def forward(self, x):
                w = torch.transpose(self.w_pre, 0, 1).relu() + self.b
                return torch.matmul(x, w)

        model = Model(self.device)
        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch(
            {
                **torch._inductor.lite_mode_options,
                "aot_inductor.use_runtime_constant_folding": True,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            self.check_model(model, example_inputs)
        # Only ops without a C shim use the proxy executor, so check the const
        # graph still makes a proxy call, and that the main graph's calls don't
        # reuse its index.
        call0 = "aoti_torch_proxy_executor_call_function(proxy_executor, 0,"
        FileCheck().check("::_const_run_impl(").check(call0).check(
            "::run_impl("
        ).check_not(call0).run(code)

    def test_constant_folding_non_dense_view(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.randn(8, 12, device=device)

            def forward(self, x):
                # Folds to a non-dense view of w with strides (1, 12).
                return x + self.w[:, :6].t()

        example_inputs = (torch.randn(6, 8, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(Model(self.device), example_inputs)

    def test_const_graph_no_autotune_at_compile_time(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(16, 16, device=device)
                self.b = torch.randn(16, device=device)

            def forward(self, x):
                w_t = torch.transpose(self.w_pre, 0, 1)
                w = torch.nn.functional.relu(w_t) + self.b
                return torch.matmul(x, w)

        example_inputs = (torch.randn(16, 16, device=self.device),)
        with config.patch(
            {
                "triton.autotune_at_compile_time": False,
                "aot_inductor.use_runtime_constant_folding": True,
            }
        ):
            self.check_model(Model(self.device), example_inputs)

    def test_cpp_gemm_template_runtime_folded_weight(self):
        # The CPP GEMM template packs a constant weight at compile time, which
        # must not happen to a weight that runtime constant folding computes.
        if self.device != "cpu":
            raise unittest.SkipTest("CPP GEMM template is CPU only")
        from torch._inductor import select_algorithm

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(16, 16, device=device)
                self.b = torch.randn(16, device=device)

            def forward(self, x):
                w = torch.transpose(self.w_pre, 0, 1).relu() + self.b
                return torch.matmul(x, w)

        def slow_aten(self, choices, name, key, benchmark, hint_override=None):
            timings = benchmark(choices) if benchmark is not None else {}
            return {
                choice: timing * 1e6
                if isinstance(choice, select_algorithm.ExternKernelCaller)
                else timing
                for choice, timing in timings.items()
            }

        example_inputs = (torch.randn(16, 16, device=self.device),)
        with (
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "CPP,ATEN",
                    "aot_inductor.use_runtime_constant_folding": True,
                }
            ),
            patch.object(select_algorithm.AlgorithmSelectorCache, "lookup", slow_aten),
        ):
            self.check_model(Model(self.device), example_inputs)

    def test_const_graph_autotune_opt_in(self):
        # The constant-folding graph runs once at model load, so by default
        # it must not inherit the slow global tuning passes (max-autotune,
        # combo-kernel benchmarking), while the main graph keeps them and
        # default autotuning stays on for both. Setting
        # `aot_inductor.autotune_const_graph` opts back into tuning it.
        from torch._inductor.graph import GraphLowering

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(16, 16, device=device)
                self.b = torch.randn(16, device=device)

            def forward(self, x):
                w = torch.transpose(self.w_pre, 0, 1).relu() + self.b
                return torch.matmul(x, w)

        example_inputs = (torch.randn(16, 16, device=self.device),)
        tuning_seen = {}
        orig_codegen = GraphLowering.codegen_with_cpp_wrapper

        def spy(graph, *args, **kwargs):
            tuning_seen["const" if graph.is_const_graph else "main"] = (
                config.max_autotune,
                config.combo_kernels_autotune,
            )
            return orig_codegen(graph, *args, **kwargs)

        autotune_patch = {
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "aot_inductor.use_runtime_constant_folding": True,
        }
        with patch.object(GraphLowering, "codegen_with_cpp_wrapper", spy):
            with config.patch(autotune_patch):
                self.check_model(Model(self.device), example_inputs)
            self.assertEqual(tuning_seen["const"], (False, 0))
            self.assertEqual(tuning_seen["main"], (True, 1))

            tuning_seen.clear()
            with config.patch(
                {**autotune_patch, "aot_inductor.autotune_const_graph": True}
            ):
                self.check_model(Model(self.device), example_inputs)
            self.assertEqual(tuning_seen["const"], (True, 1))
            self.assertEqual(tuning_seen["main"], (True, 1))

    def test_constant_folding_with_update(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(4, 4, device=device)
                self.b = torch.randn(4, device=device)

            def forward(self, x):
                w_transpose = torch.transpose(self.w_pre, 0, 1)
                w_relu = torch.nn.functional.relu(w_transpose)
                w = w_relu + self.b
                return torch.matmul(x, w)

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with (
            torch.no_grad(),
            config.patch(
                {
                    "always_keep_tensor_constants": True,
                    "aot_inductor.use_runtime_constant_folding": True,
                }
            ),
        ):
            model = Model(self.device)
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(4, 4, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        # Update with new weights on active buffer
        new_weights = {
            "L__self___b": torch.randn(4, device=self.device),
            "L__self___w_pre": torch.randn(4, 4, device=self.device),
        }
        model.w_pre = new_weights["L__self___w_pre"]
        model.b = new_weights["L__self___b"]
        expected = model(test_inputs)
        runner.update_constant_buffer(new_weights, False, False)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        # Update with new weights on inactive buffer
        new_weights = {
            "L__self___b": torch.randn(4, device=self.device),
            "L__self___w_pre": torch.randn(4, 4, device=self.device),
        }
        model.w_pre = new_weights["L__self___w_pre"]
        model.b = new_weights["L__self___b"]
        expected = model(test_inputs)
        runner.update_constant_buffer(new_weights, True, False)
        new_output = runner_call(test_inputs)
        # We have not yet swapped the buffer, new_output should be the same as the old one.
        self.assertEqual(output, new_output)
        # Swap the buffer, should get the correct result now.
        runner.swap_constant_buffer()
        new_output = runner_call(test_inputs)
        self.assertEqual(expected, new_output)

    @skip_if_device(lambda device: device != "cuda", "requires CUDA")
    @skipIfCachingAllocatorDisabled
    def test_failed_inactive_constant_folding_keeps_active_constants(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        if torch.cuda.get_allocator_backend() != "native":
            raise unittest.SkipTest("needs a memory fraction cap")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(2048, 4096, device=device))
                self.b = torch.nn.Parameter(torch.randn(2048, device=device))

            def forward(self, x):
                return x @ torch.relu(self.w.t()) + self.b

        model = Model(self.device)
        x = torch.randn(2, 4096, device=self.device)
        with config.patch(
            {
                "always_keep_tensor_constants": True,
                "aot_inductor.use_runtime_constant_folding": True,
            }
        ):
            so_path = AOTIRunnerUtil.legacy_compile(model, (x,))
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 1, self.device)
        expected = model(x)
        self.assertEqual(runner.run([x])[0], expected, atol=1e-3, rtol=1e-3)
        params = dict(model.named_parameters())
        new_weights = {
            name: params[fqn].detach() + 1
            for name, fqn in runner.get_constant_names_to_original_fqns().items()
            if fqn in params
        }
        runner.update_constant_buffer(new_weights, True, False)

        # Leave too little memory for the 32 MB folded constant. The fold
        # allocates from a fresh pool, so it can't reuse cached blocks, which
        # the cap doesn't cover.
        original_fraction = torch.cuda.get_per_process_memory_fraction()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(self.device).total_memory
        fraction = (torch.cuda.memory_reserved() + (8 << 20)) / total
        ooms = torch.cuda.memory_stats()["num_ooms"]
        pool = torch.cuda.MemPool()
        torch.cuda.set_per_process_memory_fraction(fraction)
        try:
            with self.assertRaises(RuntimeError), torch.cuda.use_mem_pool(pool):
                runner.run_const_fold(True)
        finally:
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(original_fraction)
        self.assertGreater(torch.cuda.memory_stats()["num_ooms"], ooms)
        self.assertEqual(runner.run([x])[0], expected, atol=1e-3, rtol=1e-3)

    @skip_if_device(lambda device: device == "mps", "MPS baseline mismatch")
    def test_update_inactive_constant_buffer_with_interleaved_folded_constants(self):
        if self.device == "mps":
            raise unittest.SkipTest("MPS baseline mismatch")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.fc1 = nn.Linear(2, 2, bias=True, device=device)
                self.post = nn.Linear(2, 2, bias=False, device=device)
                self.register_buffer(
                    "uie_user_memory_network",
                    torch.randn(2, 2, device=device),
                    persistent=True,
                )
                self.register_buffer(
                    "uie_item_memory_network",
                    torch.randn(2, 2, device=device),
                    persistent=True,
                )
                self.register_buffer(
                    "late_bias",
                    torch.randn(2, device=device),
                    persistent=True,
                )

            def forward(self, x):
                x = self.fc1(x)
                direct_user = torch.matmul(x, self.uie_user_memory_network)
                direct_item = torch.matmul(x, self.uie_item_memory_network)
                folded_user = torch.relu(self.uie_user_memory_network.permute(1, 0))
                folded_item = torch.relu(self.uie_item_memory_network.permute(1, 0))
                out = direct_user + direct_item
                out = out + torch.matmul(x, folded_user) + torch.matmul(x, folded_item)
                return self.post(out + self.late_bias)

        example_inputs = (torch.randn(2, 2, device=self.device),)
        with (
            torch.no_grad(),
            config.patch(
                {
                    "always_keep_tensor_constants": True,
                    "aot_inductor.use_runtime_constant_folding": True,
                }
            ),
        ):
            model = Model(self.device)
            so_path, _ = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)
        name_to_fqn = runner.get_constant_names_to_original_fqns()
        self.assertTrue(
            [name for name in name_to_fqn if name.startswith("_FOLDED_CONST_")],
            msg="Expected runtime-folded constants in generated model",
        )

        def runner_call(x):
            return runner.run([x])[0]

        test_inputs = torch.tensor([[1.0, -2.0], [3.0, -4.0]], device=self.device)
        atol = 1e-3
        rtol = 1e-3
        expected = model(test_inputs)
        self.assertEqual(expected, runner_call(test_inputs), atol=atol, rtol=rtol)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
            for b in model.buffers():
                b.add_(2.0)

        state = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        new_weights = {
            const_name: state[fqn].detach().clone()
            for const_name, fqn in name_to_fqn.items()
            if fqn in state
        }
        self.assertTrue(new_weights, msg="Expected non-empty constant update map")

        new_expected = model(test_inputs)

        runner.update_constant_buffer(new_weights, True, True)
        self.assertEqual(expected, runner_call(test_inputs), atol=atol, rtol=rtol)

        runner.swap_constant_buffer()
        self.assertEqual(new_expected, runner_call(test_inputs), atol=atol, rtol=rtol)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_gpu
    def test_update_constant_buffer_mixed_device(self):
        # Mixed-device model: GPU parameter + CPU buffer. Exercises
        # update_constant_buffer with a constants_map containing tensors on
        # different devices, which was previously rejected outright.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(4, 4, device=device)
                self.cpu_bias = torch.randn(4, device="cpu")

            def forward(self, x):
                w_transpose = torch.transpose(self.w_pre, 0, 1)
                w_relu = torch.nn.functional.relu(w_transpose)
                w = w_relu + self.cpu_bias.to(x.device)
                return torch.matmul(x, w)

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with (
            torch.no_grad(),
            config.patch({"always_keep_tensor_constants": True}),
        ):
            model = Model(self.device)
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(4, 4, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        # The compiler preserves the CPU constant (always_keep_tensor_constants)
        # and also promotes a GPU copy used in forward. To keep inference
        # correct, build new_weights from the runner's actual constants (which
        # span both devices) and write the new bias data into both the CPU
        # original and the GPU-promoted copy.
        cmap = runner.extract_constants_map(False)

        def build_new_weights():
            new_w_pre = torch.randn(4, 4, device=self.device)
            new_cpu_bias = torch.randn(4, device="cpu")
            nw = {}
            for name, t in cmap.items():
                if "w_pre" in name:
                    nw[name] = new_w_pre
                elif "cpu_bias" in name:
                    nw[name] = new_cpu_bias.to(t.device)
                else:
                    self.fail(f"unexpected constant {name}")
            return nw, new_w_pre, new_cpu_bias

        # Sanity: the runner actually holds constants on more than one device.
        devices_seen = {t.device.type for t in cmap.values()}
        self.assertIn("cpu", devices_seen)
        self.assertIn(self.device, devices_seen)
        cpu_constant_name = next(
            name for name, t in cmap.items() if t.device.type == "cpu"
        )
        device_constant_name = next(
            name for name, t in cmap.items() if t.device.type == self.device
        )

        # Mixed-device update on the active buffer.
        new_weights, new_w_pre, new_cpu_bias = build_new_weights()
        model.w_pre = new_w_pre
        model.cpu_bias = new_cpu_bias
        expected = model(test_inputs)
        runner.update_constant_buffer(new_weights, False, False)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        # Mixed-device update on the inactive buffer, then swap.
        new_weights, new_w_pre, new_cpu_bias = build_new_weights()
        model.w_pre = new_w_pre
        model.cpu_bias = new_cpu_bias
        expected = model(test_inputs)
        runner.update_constant_buffer(new_weights, True, False)
        # Not yet swapped: output should still match the previous update.
        new_output = runner_call(test_inputs)
        self.assertEqual(output, new_output)
        runner.swap_constant_buffer()
        new_output = runner_call(test_inputs)
        self.assertEqual(expected, new_output)

        bad_cpu_update = {
            cpu_constant_name: torch.randn(
                cmap[cpu_constant_name].shape,
                device=self.device,
                dtype=cmap[cpu_constant_name].dtype,
            )
        }
        with self.assertRaises(RuntimeError):
            runner.update_constant_buffer(bad_cpu_update, False, False)

        bad_user_managed_update = {
            device_constant_name: torch.randn(
                cmap[device_constant_name].shape,
                device="cpu",
                dtype=cmap[device_constant_name].dtype,
            )
        }
        with self.assertRaises(RuntimeError):
            runner.update_constant_buffer(
                bad_user_managed_update,
                True,
                False,
                True,
            )

    @requires_gpu
    def test_duplicate_constant_folding(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w1 = torch.randn(4, 4, device=device)
                self.w2 = torch.randn(4, 4, device=device)
                self.w3 = torch.randn(4, 4, device=device)
                self.w4 = torch.randn(4, 4, device=device)

            def forward(self, x):
                w_concat = torch.cat((self.w1, self.w2, self.w3, self.w4))
                return torch.cat((x, w_concat))

        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(Model(self.device), example_inputs)

    def test_autotune_with_constant_folding(self):
        class Model(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.x = torch.randn(2048, 2048, dtype=torch.float16, device=device)

            def _quantize(self, input):
                return torch.abs(input)

            def forward(self, y):
                abs_weight = self._quantize(self.x)
                abs_y = self._quantize(y)

                return abs_weight, abs_y

        input1 = (torch.rand(2048, 2048, dtype=torch.float16, device=self.device),)
        model = Model(self.device).to(self.device)

        _ = model(*input1)

        ep = torch.export.export(model, input1, dynamic_shapes=None, strict=False)
        torch._inductor.aoti_compile_and_package(
            ep, inductor_configs={"aot_inductor.use_runtime_constant_folding": True}
        )

    def test_aot_inductor_consts_cpp_build(self):
        class Model(torch.nn.Module):
            def __init__(self, device) -> None:
                super().__init__()
                self.x = torch.randn(2048, 2048, dtype=torch.float16, device=device)

            def _quantize(self, input):
                return torch.abs(input)

            def forward(self, y):
                abs_weight = self._quantize(self.x)
                abs_y = self._quantize(y)

                return abs_weight, abs_y

        input1 = (torch.rand(2048, 2048, dtype=torch.float16, device=self.device),)
        model = Model(self.device).to(self.device)

        _ = model(*input1)

        ep = torch.export.export(model, input1, dynamic_shapes=None, strict=False)
        package_path = torch._inductor.aoti_compile_and_package(
            ep,
            inductor_configs={
                "aot_inductor.use_runtime_constant_folding": True,
                "aot_inductor.use_consts_asm_build": False,
            },
        )
        compiled = torch._inductor.aoti_load_package(package_path)
        self.assertEqual(compiled(*input1), model(*input1))

    @decorateIf(
        unittest.skip("requires triton.tools.tensor_descriptor TMA support"),
        lambda params: params["tma_version"] == "new"
        and (not has_triton_tensor_descriptor_host_tma()),
    )
    @decorateIf(
        unittest.skip("requires triton.tools.experimental_descriptor TMA support"),
        lambda params: params["tma_version"] == "old"
        and (not has_triton_experimental_host_tma()),
    )
    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_cuda_tma
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_triton_kernel_on_device_tma(self, dynamic, tma_version):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_on_device_tma_new_api
            if tma_version == "new"
            else add_kernel_on_device_tma_old_api
        )

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                BLOCK_SIZE = 32
                out = torch.zeros_like(a)
                m, n = out.size()

                # Allocate workspace for on-device TMA descriptors
                # Need 128 bytes per descriptor, 3 descriptors total
                if tma_version == "old":
                    workspace = torch.zeros(3 * 128, dtype=torch.uint8, device=a.device)
                else:
                    workspace = None

                grid = (triton.cdiv(m, BLOCK_SIZE), triton.cdiv(n, BLOCK_SIZE))

                kernel[grid](
                    a,
                    b,
                    out,
                    m,
                    n,
                    workspace,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

                return out

        a = torch.randn((32 * 4, 32 * 8), device=self.device)
        b = torch.randn((32 * 4, 32 * 8), device=self.device)
        example_inputs = (a, b)

        triton.set_allocator(
            lambda size, align, stream: torch.empty(
                size, dtype=torch.int8, device=GPU_TYPE
            )
        )

        dynamic_shapes = None
        if dynamic:
            dim0 = Dim("s0", min=2, max=1024)
            dim1 = Dim("s1", min=2, max=1024)
            dynamic_shapes = {
                "a": {0: dim0, 1: None},
                "b": {0: dim1, 1: None},
            }

        self.check_model(
            Model(),
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
        )

    @skip_if_device(
        lambda device: device == "cpu" and GPU_TYPE == "xpu",
        "In this scenario, the test case will run XPU code in AOTIModelContainerRunnerCpu, which is not reasonable,See issue #140805",
    )
    @requires_gpu
    def test_multi_device(self):
        if self.device == "cpu" and GPU_TYPE == "xpu":
            raise unittest.SkipTest(
                "In this scenario, the test case will run XPU code in "
                "AOTIModelContainerRunnerCpu, which is not reasonable,"
                "See issue #140805"
            )

        class Model(torch.nn.Module):
            def forward(self, x):
                x = x + 1
                x = x.cpu()
                x = x + 2
                x = x.to(GPU_TYPE)
                return x

        example_inputs = (torch.randn(32, 64, device=self.device),)
        self.check_model(Model(), example_inputs)

    @unittest.skip(
        "install_free_tensors leads to OOM - https://github.com/pytorch/pytorch/issues/164062"
    )
    def test_large_weight(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2048, 262144)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(1, 262144, device=self.device),
            torch.randn(1, 2048, device=self.device),
        )

        # We only test compilation since we often get OOM running in CI.
        model = Model()
        model = model.to(self.device)
        AOTIRunnerUtil.compile(model, example_inputs)

    def test_constant_type_propagation(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w_pre = torch.randn(4, 4, device=device)
                self.b = torch.randn(4, device=device)

            def forward(self, x):
                w_transpose = torch.transpose(self.w_pre, 0, 1)
                w_relu = torch.nn.functional.relu(w_transpose)
                w = w_relu + self.b
                return torch.matmul(x, w)

        model = Model(self.device)
        example_inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            so_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
            FileCheck().check_not("torch::aot_inductor::ConstantType::Unknown").run(
                code
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "Mixed-device test requires GPU")
    @requires_gpu
    def test_device_moved_constant(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("Mixed-device test requires GPU")

        # testing both directions
        device_movements = [
            (torch.device(type=GPU_TYPE, index=0), torch.device("cpu")),
            (torch.device("cpu"), torch.device(type=GPU_TYPE, index=0)),
        ]

        class Model(torch.nn.Module):
            def __init__(self, from_device):
                super().__init__()
                self.register_buffer("_buf", torch.randn(6, 7, device=from_device))
                self._param = torch.nn.Parameter(
                    torch.rand(6, 7, device=from_device), requires_grad=False
                )

            def forward(self, x):
                to_device = x.device
                moved_buf = self._buf.to(to_device)
                moved_param = self._param.to(to_device)
                return moved_buf, moved_param

        with config.patch(
            {
                "aot_inductor.use_runtime_constant_folding": False,
            }
        ):
            for from_device, to_device in device_movements:
                model = Model(from_device)
                example_inputs = (torch.randn(6, 7, device=to_device),)
                _, code = run_and_get_cpp_code(
                    AOTIRunnerUtil.compile, model, example_inputs
                )
                FileCheck().check_not("torch::aot_inductor::ConstantType::Unknown").run(
                    code
                )
                FileCheck().check_count(
                    "torch::aot_inductor::ConstantType::Buffer", 2, exactly=True
                ).run(code)
                FileCheck().check_count(
                    "torch::aot_inductor::ConstantType::Parameter", 2, exactly=True
                ).run(code)

    def test_subclasses(self):
        device_to_init = self.device

        class Foo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p1 = torch.nn.Parameter(torch.ones(3, 4, device=device_to_init))
                self.p2 = torch.nn.Parameter(
                    CustomTensorPlainOut(
                        torch.ones(3, 4, device=device_to_init),
                        torch.ones(3, 4, device=device_to_init),
                    )
                )

            def forward(self, x):
                a = (2 * self.p1 + self.p2).sum()
                return x + a

        m = Foo()
        ref_x = torch.randn(3, 4, device=device_to_init)

        with torch.no_grad():
            result = AOTIRunnerUtil.run(
                m,
                (ref_x,),
            )
        actual = m(ref_x)
        self.assertTrue(same(result, actual))

    def test_large_mmaped_weights(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(512, 250112)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(1, 250112, device=self.device),
            torch.randn(1, 512, device=self.device),
        )
        with config.patch({"aot_inductor.force_mmap_weights": True}):
            self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != "cpu", "CPU coverage is sufficient")
    @unittest.skipUnless(
        sys.platform == "linux" and os.path.exists("/proc/self/maps"),
        "requires /proc/self/maps",
    )
    def test_mmaped_weights_unmapped_on_model_delete(self):
        if self.device != "cpu":
            raise unittest.SkipTest("CPU coverage is sufficient")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(16, 16))

            def forward(self, x):
                return x @ self.weight

        example_inputs = (torch.randn(4, 16, device=self.device),)
        ep = torch.export.export(Model().to(self.device), example_inputs)
        with tempfile.TemporaryDirectory() as tmp_dir:
            package_path = os.path.join(tmp_dir, "model.pt2")
            torch._inductor.aoti_compile_and_package(
                ep,
                package_path=package_path,
                inductor_configs={"aot_inductor.force_mmap_weights": True},
            )

            with zipfile.ZipFile(package_path) as package:
                wrapper_files = [
                    info
                    for info in package.infolist()
                    if info.filename.endswith(".wrapper.so")
                ]
            self.assertEqual(len(wrapper_files), 1)
            wrapper_name = pathlib.PurePosixPath(wrapper_files[0].filename).name
            wrapper_size = wrapper_files[0].file_size

            # Only the constants mapping reaches the tail of the wrapper file;
            # the loader's own writable segment stops well before it. Counting
            # by exact numbers rather than by delta keeps a mistargeted
            # predicate from making this test pass without observing anything.
            def count_weight_mappings() -> int:
                count = 0
                with open("/proc/self/maps") as maps:
                    for line in maps:
                        if f"/{wrapper_name}" not in line:
                            continue
                        address_range, permissions, offset, *_ = line.split()
                        start, end = (
                            int(value, 16) for value in address_range.split("-")
                        )
                        if (
                            permissions == "rw-p"
                            and int(offset, 16) + end - start >= wrapper_size
                        ):
                            count += 1
                return count

            gc.collect()
            self.assertEqual(count_weight_mappings(), 0)
            for _ in range(2):
                runner = torch._inductor.aoti_load_package(package_path)
                self.assertEqual(count_weight_mappings(), 1)

                del runner
                gc.collect()
                self.assertEqual(count_weight_mappings(), 0)

    @unittest.skipUnless(
        sys.platform == "linux" and os.path.exists("/proc/self/maps"),
        "requires /proc/self/maps",
    )
    def test_wrapper_so_unmapped_on_model_delete(self):
        # Running the model touches the runtime's thread_locals on this thread.
        # If any of them had a destructor, glibc would pin the wrapper .so and
        # every reload of a model in a long-lived process would leak it.
        if self.device != "cpu":
            raise unittest.SkipTest("CPU coverage is sufficient")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        example_inputs = (torch.randn(4, device=self.device),)
        ep = torch.export.export(Model(), example_inputs)
        with tempfile.TemporaryDirectory() as tmp_dir:
            package_path = os.path.join(tmp_dir, "model.pt2")
            torch._inductor.aoti_compile_and_package(ep, package_path=package_path)
            with zipfile.ZipFile(package_path) as package:
                (wrapper_name,) = [
                    pathlib.PurePosixPath(info.filename).name
                    for info in package.infolist()
                    if info.filename.endswith(".wrapper.so")
                ]

            def count_wrapper_mappings() -> int:
                with open("/proc/self/maps") as maps:
                    return sum(f"/{wrapper_name}" in line for line in maps)

            runner = torch._inductor.aoti_load_package(package_path)
            runner(*example_inputs)
            self.assertGreater(count_wrapper_mappings(), 0)

            del runner
            gc.collect()
            self.assertEqual(count_wrapper_mappings(), 0)

    def test_large_mmaped_weights_on_disk(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(512, 250112)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(1, 250112, device=self.device),
            torch.randn(1, 512, device=self.device),
        )
        with config.patch(
            {"aot_inductor.package_constants_on_disk_format": "binary_blob"}
        ):
            self.check_model(Model(), example_inputs)

    def test_with_offset(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.orig_tensor = torch.randn(2, 15, 10, device=device)[0]
                self.tensor = self.orig_tensor[5:, :]

            def forward(self, x, y):
                return (
                    x
                    + torch.nn.functional.linear(y, self.orig_tensor[:10, :])
                    + self.tensor
                )

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        self.check_model(Model(self.device), example_inputs)

    @unittest.skipIf(
        IS_FBCODE,
        "Not yet runnable in fbcode when the model.so is newly generated while older PyTorch is used",
    )
    def test_freezing(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(9, 10, device=device)
                self.padding = torch.randn(1, 10, device=device)

            def forward(self, x, y):
                padded_weight = torch.cat((self.weight, self.padding), dim=0)
                return x + torch.nn.functional.linear(y, padded_weight)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )

        with config.patch({"freezing": True}):
            self.check_model(Model(self.device), example_inputs)

    @unittest.skipIf(
        IS_FBCODE,
        "Not yet runnable in fbcode when the model.so is newly generated while older PyTorch is used",
    )
    def test_conv_freezing(self):
        dtypes = (
            [torch.bfloat16, torch.float]
            if PLATFORM_SUPPORTS_BF16 and not TEST_XPU
            else [torch.float]
        )
        for dtype, groups in itertools.product(dtypes, [1, 2]):
            iC = 2
            oC = 3

            class Model(torch.nn.Module):
                def __init__(self, device):
                    super().__init__()
                    self.weight = torch.randn(oC * groups, iC, 3, 3, device=device).to(
                        dtype
                    )

                def forward(self, y):
                    return torch.nn.functional.conv2d(y, self.weight, groups=groups)

            example_inputs = (
                torch.randn(2, iC * groups, 10, 10, device=self.device).to(dtype),
            )

            with config.patch({"freezing": True}):
                self.check_model(Model(self.device), example_inputs)

    @unittest.skipIf(
        IS_FBCODE,
        "Not yet runnable in fbcode when the model.so is newly generated while older PyTorch is used",
    )
    @tf32_on_and_off(0.005)
    def test_deconv_freezing(self):
        dtypes = [torch.float]
        if torch._C._has_mkldnn and torch.ops.mkldnn._is_mkldnn_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype, groups in itertools.product(dtypes, [2, 1]):
            iC = 4
            oC = 2

            class Model(torch.nn.Module):
                def __init__(self, device):
                    super().__init__()
                    self.weight = torch.randn(iC, oC * groups, 2, 2, device=device).to(
                        dtype
                    )

                def forward(self, y):
                    return torch.nn.functional.conv_transpose2d(
                        y, self.weight, groups=groups
                    )

            example_inputs = (torch.randn(1, iC, 3, 3, device=self.device).to(dtype),)
            with config.patch({"freezing": True}):
                self.check_model(Model(self.device), example_inputs)

    @unittest.skipIf(
        IS_FBCODE,
        "Not yet runnable in fbcode when the model.so is newly generated while older PyTorch is used",
    )
    def test_linear_freezing(self):
        dtypes = (
            [torch.bfloat16, torch.float]
            if PLATFORM_SUPPORTS_BF16 and not TEST_XPU
            else [torch.float]
        )
        for dtype in dtypes:

            class LinearModel(torch.nn.Module):
                def __init__(self, device):
                    super().__init__()
                    self.weight = torch.randn(10, 10, device=device).to(dtype)
                    self.bias = torch.randn(10, device=device).to(dtype)

                def forward(self, y):
                    return torch.nn.functional.linear(y, self.weight, self.bias)

            example_inputs = (torch.randn(10, 10, device=self.device).to(dtype),)

            with config.patch({"freezing": True}):
                model = LinearModel(device=self.device)
                self.check_model(model, example_inputs)

    def test_same_backing(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo2",
                "(Tensor a, Tensor b) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo2", "CompositeExplicitAutograd", lib=lib)
            def foo_impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return a + b

            class M(torch.nn.Module):
                def forward(self, a, b):
                    x = a.shape[0]
                    y = b.shape[0]
                    a = torch.cat([a, a])
                    a = torch.ops.mylib.foo2(a, a)
                    a = a * x
                    b = torch.cat([b, b])
                    b = torch.ops.mylib.foo2(b, b)
                    b = b * y
                    return a, b

            inp = (torch.ones(3, device=self.device), torch.ones(3, device=self.device))
            self.check_model(M(), inp)

    def test_empty_cat_dtype_promotion(self):
        class Foo(torch.nn.Module):
            def forward(self, x, y):
                z = torch.cat([x, y], dim=1)
                z = z.to(dtype=torch.bfloat16)
                return z * 2

        model = Foo()
        inps = (torch.randn(4, 10, dtype=torch.bfloat16), torch.randn(4, 0))
        self.check_model(model, inps)

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    def test_linear_dynamic_maxautotune(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(1, 1)

            def forward(self, x):
                return self.linear(x)

        model = Model().to(device=self.device)
        compile_inputs = (torch.randn(2048, 1, device=self.device),)
        dim0_x = Dim("dim0_x", min=2, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}}
        ep = torch.export.export(
            model, compile_inputs, dynamic_shapes=dynamic_shapes, strict=True
        )
        optimized = torch._inductor.aoti_load_package(
            torch._inductor.aoti_compile_and_package(
                ep,
                inductor_configs={
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                },
            )
        )
        runtime_input = torch.randn(10, 1, device=self.device)
        self.assertTrue(same(optimized(runtime_input), model(runtime_input)))
        runtime_input = torch.randn(16, 1, device=self.device)
        self.assertTrue(same(optimized(runtime_input), model(runtime_input)))
        runtime_input = torch.randn(100, 1, device=self.device)
        self.assertTrue(same(optimized(runtime_input), model(runtime_input)))

    @torch._inductor.config.patch(
        pre_grad_fusion_options={
            "normalization_pass": {},
            "remove_split_with_size_one_pass": {},
            "merge_getitem_cat_pass": {},
            "merge_stack_tahn_unbind_pass": {},
            "merge_splits_pass": {},
            "mutate_cat_pass": {},
            "split_cat_pass": {},
            "unbind_stack_pass": {},
        },
        post_grad_fusion_options={},
    )
    def test_simple_split(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.cat(tensors=torch.split(x, 4, dim=1), dim=-2)

        example_inputs = (torch.randn(2, 8, device=self.device),)
        counters.clear()
        model = Model().to(device=self.device)
        actual = AOTIRunnerUtil.legacy_run(self.device, model, example_inputs)
        self.assertTrue(same(model(*example_inputs), actual))
        self.assertEqual(counters["inductor"]["scmerge_split_removed"], 1)
        self.assertEqual(counters["inductor"]["scmerge_cat_removed"], 1)
        self.assertEqual(counters["inductor"]["scmerge_split_sections_removed"], 1)

    def test_amp_fallback_random(self):
        def fn(x, w):
            return torch.functional.F.linear(x, w)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        with config.patch({"fallback_random": True}):
            with torch.amp.autocast(device_type=self.device):
                self.check_model(fn, example_inputs)

    def test_missing_output(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                a = torch.sin(x)
                b = torch.mm(a, y)
                c = torch.cos(b)
                return c

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_output_misaligned(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                x_unsqueeze = torch.unsqueeze(x, dim=0)
                y_unsqueeze = torch.unsqueeze(y, dim=0)
                cat = torch.cat([x_unsqueeze, y_unsqueeze], dim=0)
                x_getitem = cat[0]
                y_getitem = cat[1]
                x_sigmoid = torch.sigmoid(x_getitem)
                return x_sigmoid, y_getitem

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(Model(), example_inputs)

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    @skip("Test was marked as expected failure, but does not fail always anymore.")
    def test_dynamic_smem_above_default_limit(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x @ y

        model = Model().to(self.device)
        # on A100, the generated Triton kernel for this MM
        # requires 55296 bytes of dynamic SMEM which is above
        # the A100's default dynamic SMEM limit of 49152 bytes.
        example_inputs = (
            torch.randn(10285, 96, device=self.device),
            torch.randn(96, 1, device=self.device),
        )
        self.check_model(
            model,
            example_inputs,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
        )

    @unittest.skipIf(IS_FBCODE, "Not yet runnable in fbcode")
    def test_seq(self):
        layernorm = torch.nn.LayerNorm(10)
        net = torch.nn.Sequential(
            layernorm,
            torch.nn.ReLU(),
            layernorm,
            torch.nn.ReLU(),
        )

        example_inputs = (torch.randn(10, device=self.device),)
        self.check_model(net.eval(), example_inputs)

    def test_addmm(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M = 8
        N = 6
        K = 16
        model = Model(N, K, self.device)
        batch = 2
        a = torch.randn(batch, M, K, device=self.device)
        # We should be able to call self.check_model here, but torch.export.export
        # constants (non-parameter, non-buffer) doesn't work today.
        example_inputs = (a,)
        self.check_model(model, example_inputs)

    def test_aliased_buffer_reuse(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                x = 2 * x
                y = 2 * y
                c = torch.cat([x, y], dim=-1)
                d = 1 + c
                m = torch.mm(d, d)
                return m[:, :2] + x

        example_inputs = (
            torch.randn(4, 2, device=self.device),
            torch.randn(4, 2, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_buffer_reuse(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                a = torch.sin(x)
                b = torch.cos(y)
                c = torch.mm(a, b)
                d = torch.relu(c)
                e = torch.sigmoid(d)
                f = torch.mm(x, y)
                g = e + f
                return g

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_duplicated_params(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.rand(6))
                self.q = self.p

            def forward(self, x):
                return self.p * x + self.q

        example_inputs = (torch.rand(6, device=self.device),)
        self.check_model(Model(), example_inputs)

    @unittest.skip("Skip this test, only for local test. SIGABRT is produced.")
    def test_inf(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        x = torch.randn(10, 10, device=self.device)
        x[0][0] = float("Inf")
        example_inputs = (
            x,
            torch.randn(10, 10, device=self.device),
        )
        self.check_model(
            Model().to(self.device),
            example_inputs,
            options={"debug_check_inf_and_nan": True},
        )

    @unittest.skip("Skip this test, only for local test. SIGABRT is produced.")
    def test_nan(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        x = torch.randn(10, 10, device=self.device)
        x[0][0] = float("nan")
        example_inputs = (
            x,
            torch.randn(10, 10, device=self.device),
        )
        self.check_model(
            Model().to(self.device),
            example_inputs,
            options={"debug_check_inf_and_nan": True},
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU_TYPE")
    @skipIfWindowsXPU(msg="crash on Windows XPU.")
    def test_assert_async(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU_TYPE")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                u0 = x.item()
                torch._check(u0 > 3)
                return torch.ones(u0)[0]

        x = torch.tensor(23, device=self.device)
        example_inputs = (x,)
        self.check_model(Model(), example_inputs)

    def test_simple_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                add_0 = x + y
                return torch.nn.functional.relu(input=add_0, inplace=False)

        x = torch.randn(128, 2048, device=self.device)
        y = torch.randn(128, 2048, device=self.device)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_x}}
        example_inputs = (x, y)
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skipIfMsvcCl("TODO: (xuhancn) confirm, Crash: access violation")
    def test_large_dynamic_dim(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                add_0 = x + y
                return torch.nn.functional.relu(input=add_0, inplace=False)

        x = torch.randn(128, 2048, device=self.device)
        y = torch.randn(128, 2048, device=self.device)
        # Use a dimension that exceeds the maximum value of a C long long (2^63 - 1)
        dim0_x = Dim("dim0_x", min=1, max=1171368248680556527362)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_x}}
        example_inputs = (x, y)
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @_requires_non_mps_gpu
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_fp8(self):
        # cuda only
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.out_dtype = dtype

            def forward(self, x, weight, bias, scale_a, scale_b):
                weight = weight.to(e4m3_type)
                output = torch._scaled_mm(
                    x,
                    weight,
                    bias=input_bias,
                    out_dtype=self.out_dtype,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )
                return output

        dtype = torch.float16

        a_scale = torch.Tensor([1.0]).to(device=GPU_TYPE)
        b_scale = torch.Tensor([1.0]).to(device=GPU_TYPE)
        input_bias = torch.rand(32, device=GPU_TYPE, dtype=dtype)
        weight_shape = (32, 16)
        weight = torch.rand(*weight_shape, device=GPU_TYPE, dtype=dtype).T
        a_inverse_scale = 1 / a_scale
        b_inverse_scale = 1 / b_scale

        x_shape = (16, 16)
        x = torch.rand(*x_shape, device=GPU_TYPE, dtype=dtype).to(e4m3_type)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = ({0: dim0_x}, None, None, None, None)
        self.check_model(
            Model(dtype),
            (x, weight, input_bias, a_inverse_scale, b_inverse_scale),
            dynamic_shapes=dynamic_shapes,
        )

    @skip_if_device(lambda device: device != "cuda", "requires CUDA")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FP8_GROUPED_GEMM,
        "scaled_grouped_mm is only supported on SM90 and MI300+ devices",
    )
    def test_scaled_grouped_mm(self):
        # Test torch._scaled_grouped_mm AOTI lowering
        # cuda only
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, weight, scale_a, scale_b, offsets):
                # x: [num_groups, batch, in_features] - FP8 inputs
                # weight: [total_out_features, in_features] - FP8 weights (transposed)
                # scale_a: [num_groups] - input scales
                # scale_b: [num_groups] - weight scales
                # offsets: [num_groups] - cumulative output sizes
                output = torch._scaled_grouped_mm(
                    x,
                    weight.t(),
                    scale_a=scale_a,
                    scale_b=scale_b,
                    offs=offsets,
                    use_fast_accum=True,
                )
                return output.half()

        dtype = torch.float16
        num_groups = 3
        batch_size = 64
        in_features = 128
        out_features_list = [64, 128, 256]  # Different output sizes for each group

        device = GPU_TYPE

        # Calculate offsets (cumulative output sizes)
        offsets = torch.cumsum(torch.tensor(out_features_list), dim=0).to(
            device, dtype=torch.int32
        )
        total_out_features = sum(out_features_list)

        # Create FP8 input tensors - stacked for all groups
        x_fp16 = torch.randn(
            num_groups, batch_size, in_features, dtype=dtype, device=device
        )
        x_fp8 = x_fp16.to(e4m3_type)

        # Create FP8 weight tensor - concatenated and transposed
        weight_fp16 = torch.randn(
            total_out_features, in_features, dtype=dtype, device=device
        )
        weight_fp8 = weight_fp16.to(e4m3_type)

        # Create scales
        scale_a = torch.ones(num_groups, batch_size, device=device, dtype=torch.float32)
        scale_b = torch.ones(total_out_features, device=device, dtype=torch.float32)

        self.check_model(
            Model(),
            (x_fp8, weight_fp8, scale_a, scale_b, offsets),
        )

    @_requires_non_mps_gpu
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_fp8_view_of_param(self):
        # cuda only
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, dtype, weight):
                super().__init__()
                self.out_dtype = dtype
                self.weight = weight

            def forward(self, x, bias, scale_a, scale_b):
                # test: do the view inside of the graph,
                # AOTI needs to materialize this view before passing
                # it into the scaled_mm extern kernel
                weight = self.weight.T
                output = torch._scaled_mm(
                    x,
                    weight,
                    bias=input_bias,
                    out_dtype=self.out_dtype,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )
                return output

        dtype = torch.float16

        a_scale = torch.Tensor([1.0]).to(device=self.device)
        b_scale = torch.Tensor([1.0]).to(device=self.device)
        input_bias = torch.rand(32, device=self.device, dtype=dtype)
        weight_shape = (32, 16)
        weight = torch.rand(*weight_shape, device=self.device, dtype=dtype).to(
            e4m3_type
        )
        a_inverse_scale = 1 / a_scale
        b_inverse_scale = 1 / b_scale

        x_shape = (16, 16)
        x = torch.rand(*x_shape, device=self.device, dtype=dtype).to(e4m3_type)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = ({0: dim0_x}, None, None, None)
        self.check_model(
            Model(dtype, weight),
            (x, input_bias, a_inverse_scale, b_inverse_scale),
            dynamic_shapes=dynamic_shapes,
        )

    def test_poi_multiple_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                add_0 = x + y
                return torch.nn.functional.relu(input=add_0, inplace=False)

        x = torch.randn(128, 2048, device=self.device)
        y = torch.randn(128, 2048, device=self.device)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_x}}
        list_example_inputs = [(x, y)]
        list_example_inputs.append(
            (
                torch.randn(64, 2048, device=self.device),
                torch.randn(64, 2048, device=self.device),
            ),
        )
        list_example_inputs.append(
            (
                torch.randn(211, 2048, device=self.device),
                torch.randn(211, 2048, device=self.device),
            ),
        )
        self.check_model_with_multiple_inputs(
            Model(), list_example_inputs, dynamic_shapes=dynamic_shapes
        )

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    def test_addmm_multiple_dynamic(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M = 8
        N = 6
        K = 16
        model = Model(N, K, self.device)
        batch = 2
        a = torch.randn(batch, M, K, device=self.device)
        dim0_a = Dim("dim0_a", min=1, max=2048)
        dynamic_shapes = {"a": {0: dim0_a}}
        list_example_inputs = [(a,)]
        batch = 2048
        list_example_inputs.append(
            (torch.randn(batch, M, K, device=self.device),),
        )
        batch = 128
        list_example_inputs.append(
            (torch.randn(batch, M, K, device=self.device),),
        )
        self.check_model_with_multiple_inputs(
            model,
            list_example_inputs,
            dynamic_shapes=dynamic_shapes,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
        )

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    def test_bmm_multiple_dynamic(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.bmm(a, b)

        M = 8
        N = 6
        K = 16
        model = Model()
        batch = 1024
        a = torch.randn(batch, M, K, device=self.device)
        b = torch.randn(batch, K, N, device=self.device)
        dim0_a = Dim("dim0_a", min=1, max=2048)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_a}}
        list_example_inputs = [(a, b)]
        batch = 2048
        list_example_inputs.append(
            (
                torch.randn(batch, M, K, device=self.device),
                torch.randn(batch, K, N, device=self.device),
            ),
        )
        batch = 128
        list_example_inputs.append(
            (
                torch.randn(batch, M, K, device=self.device),
                torch.randn(batch, K, N, device=self.device),
            ),
        )
        self.check_model_with_multiple_inputs(
            model,
            list_example_inputs,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
            dynamic_shapes=dynamic_shapes,
        )

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    def test_bmm_large_batch_dynamic(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.bmm(a, b)

        M, K, N = 64, 64, 64
        dtype = torch.float16
        model = Model()

        # Scale inputs so this grid-size test is not sensitive to FP16 BMM noise.
        # Outputs stay under 0.125, where 1 fp16 ULP exceeds same()'s 1e-4 tolerance.
        def make_inputs(batch):
            return (
                0.25
                * random_matrix_with_scaled_reduction_dim(
                    M, K, batch, device=self.device, dtype=dtype, reduction_dim=-1
                ),
                0.25
                * random_matrix_with_scaled_reduction_dim(
                    K, N, batch, device=self.device, dtype=dtype, reduction_dim=-2
                ),
            )

        # Compile with small batch, then run with batch > 65535 (CUDA grid.y limit)
        compile_batch = 100
        a, b = make_inputs(compile_batch)
        dim0_a = Dim("dim0_a", min=1, max=2**17)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_a}}
        list_example_inputs = [(a, b)]

        # Large batch exceeding CUDA grid.y limit of 65535
        large_batch = 70000
        list_example_inputs.append(make_inputs(large_batch))
        self.check_model_with_multiple_inputs(
            model,
            list_example_inputs,
            options={
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
            dynamic_shapes=dynamic_shapes,
        )

    @skipIfMsvcCl("TODO: (xuhancn) confirm, Crash: access violation")
    def test_foreach_multiple_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                x_unsqueeze = torch.unsqueeze(x, dim=0)
                y_unsqueeze = torch.unsqueeze(y, dim=0)
                cat = torch.cat([x_unsqueeze, y_unsqueeze], dim=0)
                return cat

        model = Model()
        x = torch.randn(128, 2048, device=self.device)
        y = torch.randn(128, 2048, device=self.device)
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_x}}
        list_example_inputs = [(x, y)]
        list_example_inputs.append(
            (
                torch.randn(64, 2048, device=self.device),
                torch.randn(64, 2048, device=self.device),
            ),
        )
        list_example_inputs.append(
            (
                torch.randn(211, 2048, device=self.device),
                torch.randn(211, 2048, device=self.device),
            ),
        )
        self.check_model_with_multiple_inputs(
            model,
            list_example_inputs,
            dynamic_shapes=dynamic_shapes,
        )

    # scaled_dot_product_flash_attention
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_BF16 and not HAS_XPU_AND_TRITON,
        "bfloat16 only supported in sm80+ or XPU",
    )
    def test_sdpa(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)[0]

        example_inputs = (
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        not PLATFORM_SUPPORTS_BF16 and not HAS_XPU_AND_TRITON,
        "bfloat16 only supported in sm80+ or XPU",
    )
    @unittest.skipIf(
        # for archs where this isn't lowered to flash attention, the math
        # backend will be used and it doesn't work for bfloat16
        not PLATFORM_SUPPORTS_FLASH_ATTENTION,
        "Some archs don't support SDPA with bfloat16",
    )
    def test_sdpa_2(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, q, k, v, x):
                t = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True
                )[0]
                return x + t

        example_inputs = (
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
            torch.randn(1, 48, 64, 64, dtype=torch.bfloat16, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    @parametrize("op", ["sdpa", "custom_op"])
    def test_unused_fallback_outputs_freed(self, op):
        # Each layer uses only the first output of a multi-output fallback:
        # flash attention through the C shim (logsumexp and RNG state are
        # unused in inference), or a custom op through the proxy executor. The
        # unused outputs must be freed right after the call, otherwise every
        # layer's copy stays alive until the model returns.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")
        if op == "sdpa" and (
            self.device != "cuda" or not PLATFORM_SUPPORTS_FLASH_ATTENTION
        ):
            raise unittest.SkipTest("requires CUDA flash attention")

        b, s, d, n_heads = 8, 1024, 64, 8

        class Model(torch.nn.Module):
            def __init__(self, n_layers):
                super().__init__()
                self.qkv = torch.nn.ModuleList(
                    torch.nn.Linear(d, 3 * d) for _ in range(n_layers)
                )

            def forward(self, x):
                for qkv in self.qkv:
                    if op == "sdpa":
                        q, k, v = (
                            qkv(x)
                            .view(b, s, 3, n_heads, -1)
                            .permute(2, 0, 3, 1, 4)
                            .unbind(0)
                        )
                        # Call the flash kernel directly so that no other SDPA
                        # backend gets picked.
                        y = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)
                        y = y[0].transpose(1, 2).reshape(b, s, d)
                    else:
                        y = torch.ops.aoti_unused_outputs.two(qkv(x))[0][..., :d]
                    x = x + y
                return x

        if op == "sdpa":
            # logsumexp, in float32
            unused_bytes_per_layer = b * n_heads * s * 4
            unused_regex = (
                r"_scaled_dot_product_flash_attention\(.*?&\w+_handle, &(\w+)_handle"
            )
        else:
            unused_bytes_per_layer = 4 * b * s * 3 * d * 2
            unused_regex = r"proxy_executor_call_function\(.*, (\w+)\}\.data\(\)\)\);"

        x = torch.randn(b, s, d, device=self.device, dtype=torch.half)
        device_module = torch.get_device_module(self.device)

        def run_and_get_peak(n_layers):
            model = Model(n_layers).to(self.device).half().eval()
            with torch.no_grad():
                package_path, code = run_and_get_cpp_code(
                    AOTIRunnerUtil.compile, model, (x,)
                )
                # Each unused output must be reset before the next call. The
                # dual-wrapper mode emits each call twice with the same names, so
                # keep the first one per name.
                calls = {}
                for line in code.splitlines():
                    if m := re.search(unused_regex, line):
                        calls.setdefault(m.group(1), line)
                self.assertEqual(len(calls), n_layers)
                lines = list(calls.values())
                for i, (name, line) in enumerate(calls.items()):
                    check = FileCheck().check(line).check(f"{name}.reset();")
                    if i + 1 < len(lines):
                        check = check.check(lines[i + 1])
                    check.run(code)

                runner = torch._inductor.aoti_load_package(package_path)
                runner(x)
                device_module.synchronize()
                baseline = device_module.memory_allocated()
                device_module.reset_peak_memory_stats()
                actual = runner(x)
                device_module.synchronize()
                peak = device_module.max_memory_allocated() - baseline
                self.assertEqual(actual, model(x), atol=1e-2, rtol=1e-2)
            return peak

        with torch.library._scoped_library("aoti_unused_outputs", "FRAGMENT") as lib:
            lib.define("two(Tensor x) -> (Tensor, Tensor)")
            lib.impl(
                "two",
                lambda x: (x.relu(), x.repeat(4, 1, 1)),
                "CompositeExplicitAutograd",
            )
            torch.library.register_fake(
                "aoti_unused_outputs::two",
                lambda x: (
                    torch.empty_like(x),
                    x.new_empty(4 * x.shape[0], *x.shape[1:]),
                ),
                lib=lib,
            )
            # Without the frees, each extra layer adds one unused output to the peak.
            self.assertLess(
                run_and_get_peak(n_layers=6) - run_and_get_peak(n_layers=2),
                unused_bytes_per_layer,
            )

    def test_unused_fallback_output_defines_unbacked_symbol(self):
        # The unused unique values define the unbacked symbol for their length,
        # which is read after the call, so they can only be freed after that.
        class Model(torch.nn.Module):
            def forward(self, x):
                _, inverse = torch.unique(x, return_inverse=True)
                return inverse + 1

        x = torch.randint(0, 5, (16,), device=self.device)
        _, code = run_and_get_cpp_code(self.check_model, Model(), (x,))

        defs = re.findall(r"(u\d+) = (\w+)\.size\(0\);", code)
        self.assertTrue(defs)
        for symbol, values in defs:
            FileCheck().check(f"{symbol} = {values}.size(0);").check(
                f"{values}.reset();"
            ).run(code)

    @skipIfNoFBGEMM
    def test_quantized_linear(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(10, 10, device=device)
                self.bias = torch.randn(10, device=device)

            def forward(self, x):
                return torch.ops.quantized.linear_dynamic_fp16_unpacked_weight(
                    x, self.weight, self.bias
                )

        example_inputs = (torch.randn(10, 10, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            _, code = run_and_get_cpp_code(
                self.check_model, Model(self.device), example_inputs
            )
        if not config.selective_decompose:
            self.assertIn("aoti_torch_cpu_wrapped_fbgemm_pack_gemm_matrix_fp16", code)
            self.assertIn("aoti_torch_cpu_wrapped_fbgemm_linear_fp16_weight", code)
            self.assertNotIn("aoti_torch_proxy_executor_call_function", code)

    @skipIfNoFBGEMM
    def test_quantized_linear_bias_none(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(10, 10, device=device)

            def forward(self, x):
                return torch.ops.quantized.linear_dynamic_fp16_unpacked_weight(
                    x, self.weight, None
                )

        example_inputs = (torch.randn(10, 10, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(Model(self.device), example_inputs)

    @skipIfNoFBGEMM
    def test_quanatized_int8_linear(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(10, 10, device=device)
                self.bias = torch.randn(10, device=device)
                self.input_scale = torch.tensor(0.1)
                self.input_zero_point = torch.tensor(0)
                self.weight_scale = torch.tensor(0.1)
                self.weight_zero_point = torch.tensor(0)
                self.output_scale = torch.tensor(0.1)
                self.output_zero_point = torch.tensor(0)
                self.out_channel = 10

            def forward(self, x):
                return torch.ops._quantized.wrapped_quantized_linear(
                    x,
                    self.input_scale,
                    self.input_zero_point,
                    self.weight,
                    self.weight_scale,
                    self.weight_zero_point,
                    self.bias,
                    self.output_scale,
                    self.output_zero_point,
                    self.out_channel,
                )

        example_inputs = (torch.randn(10, 10, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            _, code = run_and_get_cpp_code(
                self.check_model, Model(self.device), example_inputs
            )
        if not config.selective_decompose:
            self.assertIn("aoti_torch_cpu__wrapped_linear_prepack", code)
            self.assertIn("aoti_torch_cpu__wrapped_quantized_linear_prepacked", code)
            self.assertNotIn("aoti_torch_proxy_executor_call_function", code)

    @skipIfNoFBGEMM
    def test_quantized_int8_linear_lite_mode(self):
        # Lite mode skips the decomposition of wrapped_quantized_linear, and
        # only the ops it decomposes into have C shims.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(10, 10, device=device)
                self.bias = torch.randn(10, device=device)
                self.scale = torch.tensor(0.1)
                self.zero_point = torch.tensor(0)

            def forward(self, x):
                s, z = self.scale, self.zero_point
                return torch.ops._quantized.wrapped_quantized_linear(
                    x, s, z, self.weight, s, z, self.bias, s, z, 10
                )

        example_inputs = (torch.randn(10, 10, device=self.device),)
        with config.patch(torch._inductor.lite_mode_options):
            _, code = run_and_get_cpp_code(
                self.check_model, Model(self.device), example_inputs
            )
        self.assertIn("aoti_torch_proxy_executor_call_function", code)

    def test_zero_grid_with_unbacked_symbols(self):
        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                nz = torch.nonzero(x)
                b = torch.ones_like(nz, dtype=torch.float16)
                c = torch.zeros_like(nz, dtype=torch.float16)
                d = (b + c) @ y
                return d.sum()

        example_inputs = (
            torch.tensor([1, 1, 1], device=self.device),
            torch.randn((1, 32), dtype=torch.float16, device=self.device),
        )
        self.check_model(Repro(), example_inputs)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps",
        "Need triton for user-defined triton kernel",
    )
    @config.patch({"unbacked_symint_fallback": 12})
    @parametrize("shift_k", [0, 1, 2, 3])
    @parametrize("use_static_size", [True, False])
    def test_unbacked_expr_replacements(self, shift_k, use_static_size):
        """
        Test parameters
        - shift_k: Validates that torch._check assertion order doesn't affect
        results by shifting the order of torch._checks
        - use_static_size: Tests torch._check compatibility between unbacked
        symbolic expressions and static shapes
        """

        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("Need triton for user-defined triton kernel")

        def realize_out_tensor_with_size(size):
            STATIC_DIM = 256  # large enough to hit IMA w/o compute-sanitizer
            tensor = torch.ones((size, STATIC_DIM), device=self.device)
            # Realize the tensor as an intermediate buffer
            nrows, ncols = tensor.shape
            numel = tensor.numel()
            add_kernel[nrows,](
                in_ptr0=tensor,
                in_ptr1=tensor,
                out_ptr=tensor,
                n_elements=numel,
                BLOCK_SIZE=ncols,
            )
            return tensor

        class Repro(torch.nn.Module):
            def forward(self, x, y, lst):
                STATIC_SIZE = 300
                s0, s1 = x.shape
                s2, s3 = y.shape
                u0, u1, u2, u3, u100 = lst.tolist()

                expr1 = s0 + u0
                expr2 = s1 + u1
                expr3 = (s2 * s3) + (u2 // u3)  # make this one a lil complicated
                expr4 = STATIC_SIZE if use_static_size else u100

                t1 = realize_out_tensor_with_size(expr1)
                t2 = realize_out_tensor_with_size(expr2)
                t3 = realize_out_tensor_with_size(expr3)
                t4 = realize_out_tensor_with_size(expr4)

                # shift tensors to change up the torch._check order
                tensors = [t1, t2, t3, t4]
                shifted_tensors = tensors[shift_k:] + tensors[:shift_k]

                # torch.cat implicitly runs torch._check(lhs == rhs)
                cat = torch.cat(shifted_tensors, dim=1)

                return cat * cat

        # Disable cuda caching allocator to check for IMA
        with caching_allocator_disabled():
            model = Repro()
            example_inputs = (
                # s0, s1
                torch.randn((100, 200), device=self.device),
                # s2, s3
                torch.randn((100, 3), device=self.device),
                # u0, u1, u2, u3, u100
                torch.tensor(
                    [200, 100, 0, 1, 300], device=self.device, dtype=torch.int
                ),
            )
            spec = {
                "x": (Dim.DYNAMIC, Dim.DYNAMIC),
                "y": (Dim.DYNAMIC, Dim.DYNAMIC),
                "lst": (Dim.STATIC,),
            }
            self.check_model(model, example_inputs, dynamic_shapes=spec)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps", "requires triton"
    )
    @config.patch({"unbacked_symint_fallback": 12})
    @config.patch({"triton.autotune_at_compile_time": None})
    def test_replace_unbacked_symbol_with_backed_expr(self):
        # This will test how autotune_at_compile_time generates sample inputs
        # when the user torch._checks(s0 + s1 == u0).
        # We may fail with IMA if the generated input sizes aren't correct.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires triton")

        def force_realize(tensor):
            # Realize the tensor as an intermediate buffer
            nrows, ncols = tensor.shape
            numel = tensor.numel()
            add_kernel[nrows,](
                in_ptr0=tensor,
                in_ptr1=tensor,
                out_ptr=tensor,
                n_elements=numel,
                BLOCK_SIZE=ncols,
            )

        INNER_DIM = 256

        class Repro(torch.nn.Module):
            def forward(self, x, y, lengths):
                # Realize an intermediate buffer with backed shape: s0 + s1
                relevant_embeddings = torch.cat([x, y], dim=0)
                force_realize(relevant_embeddings)

                # Realize an intermediate buffer with unbacked shape: u0
                num_relevant_embeddings = lengths.nonzero().size(0)
                ones = torch.ones((num_relevant_embeddings, INNER_DIM), device=x.device)
                force_realize(ones)

                # Add deferred runtime assertion: s0 + s1 == u0
                torch._check(relevant_embeddings.size(0) == ones.size(0))
                relevant_embeddings += ones
                return relevant_embeddings * relevant_embeddings

        with caching_allocator_disabled():
            model = Repro()
            example_inputs = (
                torch.randn((1000, INNER_DIM), device=self.device),
                torch.randn((2000, INNER_DIM), device=self.device),
                torch.ones(3000),
            )
            spec = {
                "x": (Dim.DYNAMIC, Dim.STATIC),
                "y": (Dim.DYNAMIC, Dim.STATIC),
                "lengths": (Dim.DYNAMIC,),
            }
            self.check_model(model, example_inputs, dynamic_shapes=spec)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps", "requires triton"
    )
    @config.patch({"triton.autotune_at_compile_time": None})
    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_slice_independent_backed_symints_no_unbacked(self):
        # x[0:s1] where x.size(0) = s0-1 should produce Min(s1, s0-1),
        # not an unbacked symint with a bad fallback value.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires triton")

        INNER_DIM = 4224

        class Repro(torch.nn.Module):
            def forward(self, x, y):
                x_trimmed = x[:-1]
                sliced = x_trimmed[: y.size(0)]
                reshaped = sliced.reshape(-1, 128, 33)
                expanded = reshaped.unsqueeze(3).expand(-1, 128, 33, 8)
                shifts = torch.arange(0, 64, 8, device=x.device, dtype=torch.int64)
                return (expanded >> shifts) & 255

        with caching_allocator_disabled():
            model = Repro()
            example_inputs = (
                torch.randint(
                    0, 256, (200, INNER_DIM), device=self.device, dtype=torch.int64
                ),
                torch.randn(50, 8, device=self.device),
            )
            spec = {
                "x": (Dim.DYNAMIC, Dim.STATIC),
                "y": (Dim.DYNAMIC, Dim.STATIC),
            }
            self.check_model(model, example_inputs, dynamic_shapes=spec)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps", "requires triton"
    )
    @config.patch({"triton.autotune_at_compile_time": None})
    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_slice_negative_index_backed_symints_no_unbacked(self):
        # x[-s1:] where x.size(0) = s0-1 should produce Max(s0-1 - s1, 0),
        # not an unbacked symint with a bad fallback value.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires triton")

        INNER_DIM = 4224

        class Repro(torch.nn.Module):
            def forward(self, x, y):
                x_trimmed = x[:-1]
                sliced = x_trimmed[-y.size(0) :]
                reshaped = sliced.reshape(-1, 128, 33)
                expanded = reshaped.unsqueeze(3).expand(-1, 128, 33, 8)
                shifts = torch.arange(0, 64, 8, device=x.device, dtype=torch.int64)
                return (expanded >> shifts) & 255

        with caching_allocator_disabled():
            model = Repro()
            example_inputs = (
                torch.randint(
                    0, 256, (200, INNER_DIM), device=self.device, dtype=torch.int64
                ),
                torch.randn(50, 8, device=self.device),
            )
            spec = {
                "x": (Dim.DYNAMIC, Dim.STATIC),
                "y": (Dim.DYNAMIC, Dim.STATIC),
            }
            self.check_model(model, example_inputs, dynamic_shapes=spec)

    @torch.fx.experimental._config.patch("backed_size_oblivious", True)
    def test_slice_scatter_default_end_size_oblivious(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                output = torch.zeros_like(x, dtype=torch.int32)
                output[1:] = x[:-1]
                return output

        inputs = [
            (torch.arange(size, dtype=torch.int64, device=self.device),)
            for size in (2, 0, 1, 7, 35)
        ]
        self.check_model_with_multiple_inputs(
            Model(),
            inputs,
            dynamic_shapes={"x": (Dim.DYNAMIC,)},
        )

    @parametrize("gather", ["index", "batched_gather"])
    def test_autotune_at_compile_time_keeps_a_gather_unlaunched(self, gather):
        make_model = {
            "index": _gather_one_past_the_end_on_zeros,
            "batched_gather": _batched_gather_one_past_the_end_on_zeros,
        }[gather]
        kept = _check_model_keeping_device_asserts_unlaunched(
            self, *make_model(self.device)
        )
        self.assertTrue(kept)

    def test_autotune_at_compile_time_keeps_a_multi_kernel_unlaunched(self):
        from torch._inductor.codegen.multi_kernel import MultiKernelCall

        with self.assertLogs("torch._inductor.codegen.wrapper", "WARNING") as logs:
            kept = _check_model_keeping_device_asserts_unlaunched(
                self,
                *_gather_one_past_the_end_on_zeros(self.device),
                {"triton.multi_kernel": 1},
            )
        self.assertTrue(any(isinstance(k, MultiKernelCall) for k in kept))
        # The multi-kernel did not choose between its sub-kernels.
        (warning,) = logs.output
        self.assertIn("autotune_at_compile_time=False", warning)

    def test_autotune_at_compile_time_keeps_an_assert_op_unlaunched(self):
        class Model(torch.nn.Module):
            def forward(self, x, ids):
                torch._assert_async((ids > 0).all(), "ids must be positive")
                return x * ids

        ids = torch.ones(64, dtype=torch.int64, device=self.device)
        example_inputs = (torch.randn(64, device=self.device), ids)
        kept = _check_model_keeping_device_asserts_unlaunched(
            self, Model(), example_inputs
        )
        self.assertTrue(kept)

    def test_autotune_at_compile_time_keeps_nan_checks_unlaunched(self):
        # The square root of a negative random value is NaN.
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x.sqrt() + 1, y.sqrt() + 2

        example_inputs = (
            torch.ones(256, device=self.device),
            torch.ones(256, device=self.device),
        )
        kept = _check_model_keeping_device_asserts_unlaunched(
            self,
            Model(),
            example_inputs,
            {
                "runtime_triton_nan_asserts": True,
                "combo_kernels": True,
                "combo_kernels_autotune": 0,
            },
        )
        # The two independent kernels form one combo kernel.
        self.assertEqual(len({k.inductor_meta["kernel_name"] for k in kept}), 1)

    @parametrize(
        "benchmark",
        ["none", "template_fusion", "multi_kernel_hints", "prologue_after_epilogue"],
    )
    def test_autotune_at_compile_time_keeps_a_template_unlaunched(self, benchmark):
        if self.device != GPU_TYPE or not is_big_gpu():
            raise unittest.SkipTest("requires modern GPU to run max-autotune")

        # On zeros, the gather reads row 64 of 64. Without fusion benchmarking the
        # gather is fused into the matmul template; with it, the fusion is judged
        # without launching the gather.
        class Model(torch.nn.Module):
            def forward(self, a, b, w, idx):
                return a @ b + w[idx + 64]

        # The gather fuses into the template as an epilogue first, and the
        # prologue a * 2 is then judged on the template that holds it.
        class EpilogueThenPrologue(torch.nn.Module):
            def forward(self, a, b, w, idx):
                return ((a * 2) @ b) * w[idx + 64]

        example_inputs = (
            torch.randn(64, 32, device=self.device),
            torch.randn(32, 64, device=self.device),
            torch.randn(64, 64, device=self.device),
            torch.full((64,), -64, dtype=torch.int64, device=self.device),
        )
        # The fused template has one config, so keeping it loses nothing to warn about.
        no_warning = (
            self.assertNoLogs("torch._inductor.codegen.wrapper", "WARNING")
            if benchmark == "none"
            else contextlib.nullcontext()
        )
        with no_warning:
            kept = _check_model_keeping_device_asserts_unlaunched(
                self,
                EpilogueThenPrologue()
                if benchmark == "prologue_after_epilogue"
                else Model(),
                example_inputs,
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "prologue_fusion": True,
                    "benchmark_template_fusion": benchmark != "none",
                    "multi_kernel_hints": [64]
                    if benchmark == "multi_kernel_hints"
                    else [],
                },
            )
        if benchmark == "none":
            self.assertTrue(
                any(k.heuristic_type == HeuristicType.TEMPLATE for k in kept)
            )
        else:
            self.assertTrue(kept)

    @config.patch({"triton.autotune_at_compile_time": None})
    def test_stride_with_unbacked_expr(self):
        class Repro(torch.nn.Module):
            def forward(self, x, y):
                u0 = x.item()
                torch._check(u0 >= 1)
                s0 = y.size(0)
                expr = u0 * s0
                sevens = torch.empty_strided(
                    size=(10, expr, 32), stride=(expr * 32, 32, 1), device=x.device
                ).fill_(7)
                return sevens * 3

        example_inputs = (
            torch.scalar_tensor(2, dtype=torch.int, device=self.device),
            torch.ones(8, device=self.device),
        )
        self.check_model(Repro(), example_inputs)

    def test_size_with_unbacked_add_expr(self):
        # Tests AOTI autotuning to make sure the correct input tensor sizes
        # are generated for sizes that include an expr such as s0 + u0.

        class Repro(torch.nn.Module):
            def forward(self, values, repeats, mask, embeddings, x, z, scalar):
                repeat_interleave = torch.repeat_interleave(values, repeats)
                index = torch.clamp(repeat_interleave, min=0, max=400).int()
                index_select = torch.index_select(embeddings, 0, index)

                backed = z.size(0)
                unbacked = scalar.item()

                unbacked_add_expr = backed + unbacked
                repeated = x.repeat(unbacked_add_expr, 1)
                return torch.cat([repeated, index_select], dim=1)

        example_inputs = (
            torch.ones(64, dtype=torch.int64, device=self.device),
            torch.ones(64, dtype=torch.int64, device=self.device) * 12,
            torch.ones((768,), dtype=torch.int64, device=self.device).bool(),
            torch.randn((401, 8), dtype=torch.bfloat16, device=self.device),
            torch.randn((1, 256), dtype=torch.bfloat16, device=self.device),
            torch.ones(758, 127, dtype=torch.int64, device=self.device),
            torch.scalar_tensor(10, dtype=torch.int32, device=self.device),
        )
        spec = {
            "values": (Dim.DYNAMIC,),
            "repeats": (Dim.DYNAMIC,),
            "mask": (Dim.DYNAMIC,),
            "embeddings": (Dim.DYNAMIC, Dim.STATIC),
            "x": (Dim.STATIC, Dim.STATIC),
            "z": (Dim.DYNAMIC, Dim.STATIC),
            "scalar": (),
        }
        self.check_model(Repro(), example_inputs, dynamic_shapes=spec)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @skipIfWindowsXPU(msg="crash on Windows XPU.")
    @config.patch({"unbacked_symint_fallback": 128})
    def test_size_with_unbacked_add_expr_transitive(self):
        # Edge case with torch._check(expr1, expr2) + torch._check(expr2, unbacked).
        # When generating example input sizes for autotuning, it should coalesce
        # expr1, expr2, unbacked into a single size.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Repro(torch.nn.Module):
            def forward(self, values, repeats, mask, embeddings, x, y, z, lst):
                index = torch.repeat_interleave(values, repeats)
                index_select = torch.index_select(embeddings, 0, index)

                u0, u1 = lst.tolist()
                backed0, backed1 = z.size(0), z.size(1)

                repeated0 = y.repeat(backed0 + u0, 1)
                repeated1 = x.repeat(backed1 + u1, 1)
                out1 = torch.empty_like(repeated1)
                add_kernel[(out1.numel(),)](
                    repeated1, repeated1, out1, out1.numel(), BLOCK_SIZE=2
                )

                # Implicitly add torch._check(expr2, unbacked)
                cat = torch.cat([out1, index_select], dim=1)
                add = repeated0 + repeated1

                # Explicitly add torch._check(expr1, expr2)
                torch._check(repeated0.size(0) == out1.size(0))
                return cat, add

        example_inputs = (
            torch.ones(64, dtype=torch.int64, device=self.device),
            torch.ones(64, dtype=torch.int64, device=self.device) * 24,
            torch.ones((768,), dtype=torch.int64, device=self.device).bool(),
            torch.randn((401, 8), dtype=torch.bfloat16, device=self.device),
            torch.randn((2, 256), dtype=torch.bfloat16, device=self.device),
            torch.randn((2, 256), dtype=torch.bfloat16, device=self.device),
            torch.ones(758, 758, dtype=torch.int64, device=self.device),
            torch.tensor([10, 10], dtype=torch.int32, device=self.device),
        )
        spec = {
            "values": (Dim.DYNAMIC,),
            "repeats": (Dim.DYNAMIC,),
            "mask": (Dim.DYNAMIC,),
            "embeddings": (Dim.DYNAMIC, Dim.STATIC),
            "x": (Dim.DYNAMIC, Dim.STATIC),
            "y": (Dim.DYNAMIC, Dim.STATIC),
            "z": (Dim.DYNAMIC, Dim.DYNAMIC),
            "lst": (Dim.STATIC,),
        }
        self.check_model(Repro(), example_inputs, dynamic_shapes=spec)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @config.patch({"unbacked_symint_fallback": 128})
    def test_size_with_unbacked_add_and_mul_expr(self):
        # Edge case with torch._check(add_expr, mul_expr). When generating example
        # input sizes for autotuning, make sure they coalesce into a single size.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Repro(torch.nn.Module):
            def forward(self, values, repeats, mask, embeddings, x, y, z, lst):
                u0, u1, u2 = lst.tolist()
                backed = z.size(0)
                backed1 = z.size(1)

                unbacked_add_expr = backed + u0
                unbacked_mul_expr = backed1 + (u1 * u2)
                repeated0 = x.repeat(unbacked_add_expr, 1)
                repeated1 = y.repeat(unbacked_mul_expr, 1)
                out0 = torch.empty_like(repeated0)
                out1 = torch.empty_like(repeated1)
                add_kernel[(out0.numel(),)](
                    repeated0, repeated0, out0, out0.numel(), BLOCK_SIZE=2
                )
                add_kernel[(out1.numel(),)](
                    repeated1, repeated1, out1, out1.numel(), BLOCK_SIZE=2
                )

                return torch.cat([out1, out0], dim=1)

        example_inputs = (
            torch.ones(64, dtype=torch.int64, device=self.device),
            torch.ones(64, dtype=torch.int64, device=self.device) * 24,
            torch.ones((768,), dtype=torch.int64, device=self.device).bool(),
            torch.randn((401, 8), dtype=torch.bfloat16, device=self.device),
            torch.randn((2, 256), dtype=torch.bfloat16, device=self.device),
            torch.randn((2, 256), dtype=torch.bfloat16, device=self.device),
            torch.ones(758, 758, dtype=torch.int64, device=self.device),
            torch.tensor([10, 5, 2], dtype=torch.int32, device=self.device),
        )
        spec = {
            "values": (Dim.DYNAMIC,),
            "repeats": (Dim.DYNAMIC,),
            "mask": (Dim.DYNAMIC,),
            "embeddings": (Dim.DYNAMIC, Dim.STATIC),
            "x": (Dim.DYNAMIC, Dim.STATIC),
            "y": (Dim.DYNAMIC, Dim.STATIC),
            "z": (Dim.DYNAMIC, Dim.DYNAMIC),
            "lst": (Dim.STATIC,),
        }
        self.check_model(Repro(), example_inputs, dynamic_shapes=spec)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_wide_tolist_sum_precomputed_for_triton_autotune(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Repro(torch.nn.Module):
            def forward(self, x, sizes):
                return x * sum(sizes.tolist())

        n = 1000
        example_inputs = (
            torch.randn(4, device=self.device),
            torch.ones(n, dtype=torch.int64, device=self.device),
        )
        dynamic_shapes = {
            "x": (Dim.STATIC,),
            "sizes": (Dim.STATIC,),
        }
        self.check_model(Repro(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_FLASH_ATTENTION, "Some archs don't support flash SDPA"
    )
    @unittest.skipIf(
        TEST_XPU and not PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU,
        "XPU Flash Attention is not supported",
    )
    def test_fallback_kernel_with_symexpr_output(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Module(torch.nn.Module):
            def forward(self, q, k, v):
                q = q.reshape(
                    q.shape[0],
                    2,
                    q.shape[2] * q.shape[3],
                    q.shape[1] // 2,
                )
                k = k.reshape(
                    k.shape[0],
                    2,
                    k.shape[2] * k.shape[3],
                    k.shape[1] // 2,
                )
                v = v.reshape(
                    v.shape[0],
                    2,
                    v.shape[2] * v.shape[3],
                    v.shape[1] // 2,
                )

                res = torch.ops.aten._scaled_dot_product_flash_attention.default(
                    q,
                    k,
                    v,
                )
                return res[0]

        m = Module().to(device=self.device)
        # Use head_dim = q.shape[1] // 2 = 64, which is supported by both CUDA
        # and XPU flash attention (XPU supports: 64, 96, 128, 192).
        tensor_shape = (4, 128, 4, 4)
        inputs = (
            torch.randn(tensor_shape, dtype=torch.float16, device=self.device),
            torch.randn(tensor_shape, dtype=torch.float16, device=self.device),
            torch.randn(tensor_shape, dtype=torch.float16, device=self.device),
        )

        dynamic_shapes = {
            "q": {2: Dim.DYNAMIC, 3: Dim.DYNAMIC},
            "k": {2: Dim.DYNAMIC, 3: Dim.DYNAMIC},
            "v": {2: Dim.DYNAMIC, 3: Dim.DYNAMIC},
        }
        ep = torch.export.export(m, inputs, dynamic_shapes=dynamic_shapes, strict=False)
        path = torch._inductor.aot_compile(ep.module(), inputs)
        aot_model = torch._export.aot_load(path, device=self.device)
        torch.testing.assert_close(m(*inputs), aot_model(*inputs))

    @unittest.skipIf(IS_MACOS, "fp8 is not supported on Mac")
    def test_aoti_fp8(self):
        if self.device != "cpu" and not PLATFORM_SUPPORTS_FP8:
            raise unittest.SkipTest(
                "FP8 is only supported on H100+, SM 8.9 and MI300+ devices"
            )

        class M(torch.nn.Module):
            def forward(self, x1, x2):
                return x1.to(torch.float32) + x2.to(torch.float32)

        m = M().eval().to(self.device)
        x = torch.randn(16, 16, device=self.device)
        x1 = x.to(torch.float8_e4m3fn)
        x2 = x.to(torch.float8_e5m2)

        self.check_model(m, (x1, x2))

    def test_aoti_constant_tensor(self):
        class Foo(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.a = torch.ones(4, 4, device=device)
                self.b = torch.ones(4, 4, device=device)

            def forward(self, x):
                return torch.ops.aten.linear.default(x, self.a, self.b)

        example_inputs = (torch.ones(4, 4, device=self.device),)
        self.check_model(Foo(self.device), example_inputs)

    def test_aoti_constant_tensor_name_collision(self):
        class SubModule(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.register_buffer(
                    "_tensor_constant1",
                    torch.ones(1, device=device, dtype=torch.float32),
                    persistent=True,
                )

            def forward(self, x):
                return self.linear(x)

        class Foo(torch.nn.Module):
            def __init__(self, user_float_feature_idx, device):
                super().__init__()
                self.user_float_feature_idx = user_float_feature_idx
                self.register_buffer(
                    "_tensor_constant0",
                    torch.ones(5, device=device, dtype=torch.float32),
                    persistent=True,
                )
                self.register_buffer(
                    "_tensor_constant1",
                    torch.ones(1, device=device, dtype=torch.float32),
                    persistent=True,
                )
                self.sub_mod = SubModule(device)

            def forward(self, x):
                self._tensor_constant0[1:2] = 1
                return (
                    torch.index_select(
                        x, 1, torch.tensor(self.user_float_feature_idx, device=x.device)
                    ),
                    self._tensor_constant0,
                    self._tensor_constant1,
                    self.sub_mod._tensor_constant1,
                )

        example_inputs = (torch.ones(4, 4, device=self.device),)
        user_float_feature_idx = [1]
        # we have to have run_decomposition first to trigger the name collision
        ep = torch.export.export(
            Foo(user_float_feature_idx, self.device), example_inputs, strict=False
        ).run_decompositions()
        gm = ep.module()
        self.check_model(gm.to(self.device), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_large_grid(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, primals_5):
                view = torch.ops.aten.reshape.default(primals_5, [-1, 2, 4])
                primals_5 = None
                permute = torch.ops.aten.permute.default(view, [0, 2, 1])
                clone = torch.ops.aten.clone.default(
                    permute, memory_format=torch.contiguous_format
                )
                return clone

        # let y_grid = 65537
        s0 = 16777472
        s1 = 8
        example_inputs = (torch.rand(s0, s1, device=self.device),)
        self.check_model(Model(), example_inputs)

    def test_cond_simple(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.Simple(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_nested(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_abc = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "p0": {},
            "p1": {},
            "p2": {},
            "a": {0: dim0_abc, 1: None},
            "b": {0: dim0_abc, 1: None},
            "c": {0: dim0_abc, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.Nested(),
            prepend_predicates(inputs, num_predicates=3),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_nested_lite_mode(self):
        # With all ops falling back, the nested subgraphs keep tensor constants,
        # which the model constructor looks up on the root graph.
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        with config.patch(torch._inductor.lite_mode_options):
            self.check_model_with_multiple_inputs(
                CondModels.Nested(),
                prepend_predicates(inputs, num_predicates=3),
            )

    def test_cond_with_parameters(self):
        inputs = (torch.randn((10, 20), device=self.device),)
        dim0_abc = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_abc, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.Parameters(self.device),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_with_reinterpret_view_inputs_outputs(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        # TODO: the min value need to be 5 because in the body_fn, we're slicing over z1[2:],
        # since the output size is [dim0_ab-3], when we extract tensor metadata out of the output
        # we call guard_size_oblivious, which assumes the dim0_ab-3 != 0 or 1. So we have to set
        # the minimum to 5 for now. We need to relax this restriction either by writing a less
        # constrained shape checking in fake impl of cond.
        dim0_ab = Dim("s0", min=5, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.ReinterpretView(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_gpu
    def test_cond_with_replace_view_ops(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class CondModelWithViewAndLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, cache, x):
                def true_fn(cache, x):
                    return cache + 1.0

                def false_fn(cache, x):
                    return self.linear(x).view(1, 2, 4, 4)

                cache_is_initialized = (cache != 0).any()
                return torch.cond(cache_is_initialized, false_fn, false_fn, [cache, x])

        example_input = (
            torch.zeros(1, 2, 4, 4, dtype=torch.float32, device=self.device),
            torch.randn(8, 4, dtype=torch.float32, device=self.device),
        )
        model = CondModelWithViewAndLinear().to(device=self.device)
        exported_program = torch.export.export(model, example_input)
        program = exported_program.run_decompositions()
        program = program._transform_do_not_use(ReplaceViewOpsWithViewCopyOpsPass())
        with config.patch(
            {"max_autotune": True, "max_autotune_gemm_backends": "TRITON,ATEN"}
        ):
            torch._inductor.aoti_compile_and_package(program)

    def test_cond_with_multiple_outputs(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
            torch.randn((30, 40), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dim0_c = Dim("s1", min=2, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
            "c": {0: dim0_c, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.MultipleOutputs(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_with_outer_code_before_after(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.OuterCode(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_use_buffers_from_outer_scope(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_abc = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "p": {},
            "a": {0: dim0_abc, 1: None},
            "b": {0: dim0_abc, 1: None},
            "c": {0: dim0_abc, 1: None},
        }
        self.check_model_with_multiple_inputs(
            CondModels.OuterBuffers(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @common_utils.parametrize("dynamic", [False, True])
    def test_cond_non_tensor_predicates(self, dynamic):
        inputs1 = (
            torch.randn((10, 20), device=self.device),
            torch.randn((15, 20), device=self.device),
        )
        inputs2 = (
            torch.randn((10, 20), device=self.device),
            torch.randn((5, 20), device=self.device),
        )
        inputs = (inputs1,)
        dynamic_shapes = None
        if dynamic:
            inputs = (inputs1, inputs2)
            dim0_a = Dim("s0", min=2, max=1024)
            dim0_b = Dim("s1", min=2, max=1024)
            dynamic_shapes = {
                "a": {0: dim0_a, 1: None},
                "b": {0: dim0_b, 1: None},
            }
        self.check_model_with_multiple_inputs(
            CondModels.WithNonTensorPredicate(),
            inputs,
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_unbacked_symint_predicate(self):
        x = torch.randn((28, 28), device=self.device)
        input_true = (x, torch.tensor(1, device=self.device))
        input_false = (x, torch.tensor(-1, device=self.device))
        self.check_model_with_multiple_inputs(
            CondModels.UnbackedSymIntPredicate(), [input_true, input_false]
        )

    @common_utils.parametrize("dynamic", [False, True])
    def test_cond_unbacked_symint_closure(self, dynamic):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((15, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dynamic_shapes = None
        if dynamic:
            dim0_a = Dim("s0", min=2, max=1024)
            dim0_b = Dim("s1", min=2, max=1024)
            dynamic_shapes = {
                "p": {},
                "x": {0: dim0_a, 1: None},
                "y": {0: dim0_b, 1: None},
                "z": {0: dim0_a, 1: None},
            }
        self.check_model_with_multiple_inputs(
            CondModels.UnbackedSymIntClosure(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @skipIfMsvcCl("TODO: (xuhancn) confirm, Crash: access violation")
    @common_utils.parametrize("dynamic", [False, True])
    def test_cond_mismatched_branch_output(self, dynamic):
        inputs = (
            torch.randn(10, 20, device=self.device),
            torch.randn(10, 20, device=self.device),
            torch.randn(10, 20, device=self.device),
        )
        dynamic_shapes = None
        if dynamic:
            # Note the minimum has to be 4 because the model
            # is slicing over the first dim with [2:], if first
            # dim is 2 or 3, the slicing will be 0/1 specialized,
            # causing a constraint violation error.
            dim0_a = Dim("s0", min=4, max=1024)
            dim0_b = Dim("s1", min=4, max=1024)
            dynamic_shapes = {
                "p": {},
                "x": {0: dim0_a, 1: None},
                "y": {0: dim0_b, 1: None},
                "z": {0: dim0_a, 1: None},
            }
        self.check_model_with_multiple_inputs(
            CondModels.MismatchedOutputSize(),
            prepend_predicates(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_symint_input(self):
        class M(torch.nn.Module):
            def forward(self, x, y, z):
                a = y.shape[0]
                b = z.shape[0]

                def true_fn(x):
                    return x + a

                def false_fn(x):
                    return x + b * z

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (x,))

        input1 = (
            torch.ones(3, 3, device=self.device),
            torch.ones(5, device=self.device),
            torch.ones(3, 3, device=self.device),
        )
        input2 = (
            torch.ones(10, 3, device=self.device),
            torch.ones(6, device=self.device),
            torch.ones(10, 3, device=self.device),
        )
        inputs = (input1, input2)
        dynamic_shapes = {"x": {0: Dim("d")}, "y": {0: Dim("d1")}, "z": {0: Dim("d")}}
        self.check_model_with_multiple_inputs(
            M(),
            inputs,
            dynamic_shapes=dynamic_shapes,
        )

    def test_cond_symint_input_disable_one_pass(self):
        class M(torch.nn.Module):
            def forward(self, x, y, z):
                a = y.shape[0]
                b = z.shape[0]

                def true_fn(x):
                    return x + a

                def false_fn(x):
                    return x + b * z

                return torch.cond(x.shape[0] > 5, true_fn, false_fn, (x,))

        input1 = (
            torch.ones(3, 3, device=self.device),
            torch.ones(5, device=self.device),
            torch.ones(3, 3, device=self.device),
        )
        input2 = (
            torch.ones(10, 3, device=self.device),
            torch.ones(6, device=self.device),
            torch.ones(10, 3, device=self.device),
        )
        inputs = (input1, input2)
        dynamic_shapes = {"x": {0: Dim("d")}, "y": {0: Dim("d1")}, "z": {0: Dim("d")}}
        with torch._inductor.config.patch({"triton.autotune_at_compile_time": False}):
            self.check_model_with_multiple_inputs(
                M(),
                inputs,
                dynamic_shapes=dynamic_shapes,
            )

    @skip_if_device(
        lambda device: device != "cuda" and device != "xpu", "requires CUDA or XPU"
    )
    @common_utils.parametrize("max_autotune", [False, True])
    def test_cond_cpu_predicate_cuda_operands(self, max_autotune):
        """
        Test torch.cond with CPU predicate and CUDA operands.
        This is a regression test for the bug where inductor incorrectly
        determined device from [predicate] + operands, causing CPU predicates
        to force CUDA outputs onto CPU during autotuning.
        """
        if self.device != "cuda" and self.device != "xpu":
            raise unittest.SkipTest("requires CUDA or XPU")

        class Model(torch.nn.Module):
            def __init__(self, input_dim=4, hidden_dim=8):
                super().__init__()
                self.true_linear = torch.nn.Linear(input_dim, hidden_dim, bias=True)
                self.false_linear = torch.nn.Linear(input_dim, hidden_dim, bias=True)
                self.another_linear = torch.nn.Linear(hidden_dim, hidden_dim, bias=True)

            def forward(self, predicate: torch.Tensor, x: torch.Tensor):
                def true_fn(x):
                    return self.true_linear(x) * 2.0

                def false_fn(x):
                    return self.false_linear(x) + 1.0

                res = torch.cond(predicate, true_fn, false_fn, (x,))
                return self.another_linear(res)

        # Predicate on CPU, data on CUDA
        predicate = torch.tensor(True, dtype=torch.bool, device="cpu")
        x = torch.randn(4, 4, device=self.device)
        example_inputs = (predicate, x)

        with config.patch({"max_autotune": max_autotune}):
            self.check_model(
                Model().to(self.device),
                example_inputs=example_inputs,
            )

    def test_switch_simple(self):
        inputs = (torch.randn((10, 20), device=self.device),)
        dim0_x = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "idx": {},
            "x": {0: dim0_x, 1: None},
        }
        self.check_model_with_multiple_inputs(
            SwitchModels.Simple(),
            prepend_counters(inputs, counter_values=(0, 1, 2)),
            dynamic_shapes=dynamic_shapes,
        )

    def test_while_loop_simple(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "ci": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.Simple(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @common_utils.parametrize("view_kind", ["repeat", "dtype", "slice"])
    @common_utils.parametrize("iterations", [0, 1, 3])
    def test_while_loop_captured_view_handle_lifetime(self, view_kind, iterations):
        # A no-op or dtype view creates an owning handle expression before the
        # loop. Condition/body binding must borrow it across all iterations.
        class Model(torch.nn.Module):
            def forward(self, x, y):
                if view_kind == "repeat":
                    y = y.repeat_interleave(1, 0)
                elif view_kind == "dtype":
                    y = y.view(torch.int32)
                else:
                    y = y[1:]
                return torch.while_loop(
                    lambda i, x: i < iterations,
                    lambda i, x: (i + 1, x + y),
                    (torch.zeros((), dtype=torch.int64, device=x.device), x),
                )

        def inputs():
            if view_kind == "dtype":
                x = torch.randint(0, 10, (4,), device=self.device, dtype=torch.int32)
                # Small integer bit patterns avoid overflow after viewing y back
                # as int32, without doing floating-point arithmetic on its data.
                y = torch.randint(0, 10, (4,), device=self.device, dtype=torch.int32)
                y = y.view(torch.float32)
            else:
                x = torch.randn(4, device=self.device)
                y = torch.randn(5 if view_kind == "slice" else 4, device=self.device)
            return x, y

        model = Model()
        example_inputs = inputs()
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            package_path = torch._inductor.aoti_compile_and_package(
                torch.export.export(model, example_inputs)
            )
        compiled = AOTIRunnerUtil.load_package(package_path)
        for _ in range(3):
            args = inputs()
            self.assertEqual(compiled(*args), model(*args))

    def test_while_loop_nested(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "ci": {},
            "cj": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.Nested(),
            prepend_counters(inputs, num_counters=2),
            dynamic_shapes=dynamic_shapes,
        )

    def test_while_loop_with_outer_code(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "c": {},
            "a": {0: dim0_ab, 1: None},
            "b": {0: dim0_ab, 1: None},
        }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.OuterCode(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @_requires_non_mps_gpu
    def test_while_loop_with_parameters(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        inputs = (
            torch.randn(
                (
                    10,
                    20,
                ),
                dtype=torch.float64,
                device=self.device,
            ),
        )
        dim0_a = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "c": {},
            "a": {0: dim0_a, 1: None},
        }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.Parameters(self.device),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_while_loop_with_outer_buffers(self):
        inputs = (
            torch.randn((10, 20), device=self.device),
            torch.randn((10, 20), device=self.device),
        )
        # dynamic shapes don't work now due to
        # https://github.com/pytorch/pytorch/issues/123596
        # dim0_ab = Dim("s0", min=2, max=1024)
        # dynamic_shapes = {
        #     "c": {},
        #     "a": {0: dim0_ab, 1: None},
        #     "b": {0: dim0_ab, 1: None},
        # }
        dynamic_shapes = None
        self.check_model_with_multiple_inputs(
            WhileLoopModels.OuterBuffers(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_while_loop_with_pytree_inputs(self):
        inputs = (
            torch.tensor(0, device=self.device),
            (
                [torch.randn(10, 20, device=self.device)],
                {
                    "x": torch.randn(10, 20, device=self.device),
                    "y": torch.randn(10, 20, device=self.device),
                },
            ),
        )
        self.check_model_with_multiple_inputs(
            WhileLoopModels.PytreeCarry(),
            [inputs],
            dynamic_shapes=None,
        )

    @common_utils.parametrize("dynamic", [False, True])
    def test_while_loop_with_unbacked_symint_closure(self, dynamic):
        inputs = (
            torch.randn(10, 20, device=self.device),
            torch.randn(10, 20, device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = None
        if dynamic:
            dynamic_shapes = {
                "c": {},
                "a": {0: dim0_ab, 1: None},
                "b": {0: dim0_ab, 1: None},
            }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.UnbackedSymIntClosure(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @common_utils.parametrize("dynamic", [False, True])
    def test_while_loop_with_mixed_device(self, dynamic):
        inputs = (
            torch.randn(10, 20, device=self.device),
            torch.randn(10, 20, device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = None
        if dynamic:
            dynamic_shapes = {
                "c": {},
                "a": {0: dim0_ab, 1: None},
                "b": {0: dim0_ab, 1: None},
            }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.MixedDevice(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @common_utils.parametrize("dynamic", [False, True])
    def test_while_loop_with_sym_expr_cond(self, dynamic):
        inputs = (
            torch.randn(10, 20, device=self.device),
            torch.randn(10, 20, device=self.device),
        )
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = None
        if dynamic:
            dynamic_shapes = {
                "c": {},
                "a": {0: dim0_ab, 1: None},
                "b": {0: dim0_ab, 1: None},
            }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.SymExprCond(),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    def test_symint_in_tensor_arg_lite_mode(self):
        # The int64 add has no C-shim-compatible scalar ABI, so the fallback goes
        # through the proxy executor, which cannot take the SymInt as a tensor.
        class Model(torch.nn.Module):
            def forward(self, c, b):
                return c + torch.nonzero(b).size(0)

        inputs = (
            torch.tensor(3, device=self.device),
            torch.tensor([0, 1, 1, 0], device=self.device),
        )
        with config.patch(torch._inductor.lite_mode_options):
            self.check_model(Model(), inputs)

    @common_utils.parametrize("dynamic", [False, True])
    def test_while_loop_with_conv(self, dynamic):
        inputs = (torch.randn(2, 4, 4, 4, device=self.device, dtype=torch.float64),)
        dim0_ab = Dim("s0", min=2, max=1024)
        dynamic_shapes = None
        if dynamic:
            dynamic_shapes = {
                "c": {},
                "x": {0: dim0_ab, 1: None},
            }
        self.check_model_with_multiple_inputs(
            WhileLoopModels.Conv(self.device),
            prepend_counters(inputs),
            dynamic_shapes=dynamic_shapes,
        )

    @config.patch({"is_predispatch": True})
    def test_constant(self):
        class M(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.device = device

            def forward(self, x):
                t = torch.tensor(x.size(-1), device=self.device, dtype=torch.float)
                t = torch.sqrt(t * 3)
                return x * t

        self.check_model(M(self.device), (torch.randn(5, 5, device=self.device),))

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(IS_MACOS, "no CUDA on Mac")
    def test_zero_grid_with_backed_symbols(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, b):
                return x + b

        example_inputs = (
            torch.randn((3, 2), device=self.device),
            torch.randn((1, 2), device=self.device),
        )
        dynamic_shapes = {
            "x": {0: Dim("dx"), 1: Dim.STATIC},
            "b": None,
        }

        # Compile & run model where dynamic dim size > 0.
        package_path: str = AOTIRunnerUtil.compile(
            Repro(),
            example_inputs,
            dynamic_shapes=dynamic_shapes,
        )
        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        aot_inductor_module(*example_inputs)

        # Re-run where dynamic dim size is 0.
        example_inputs = (
            torch.randn((0, 2), device=self.device),
            torch.randn((1, 2), device=self.device),
        )
        actual = aot_inductor_module(*example_inputs)
        expected = Repro()(*example_inputs)
        torch.testing.assert_close(actual, expected)

    def test_repeat_interleave(self):
        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.repeat_interleave.Tensor(x, output_size=12)

        example_inputs = (torch.ones((1,), dtype=torch.int32, device=self.device) * 12,)
        self.check_model(Repro(), example_inputs)

    def test_dynamic_cat(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        a = torch.randn(2, 4, device=self.device)
        b = torch.randn(3, 4, device=self.device)
        dim0_a = Dim("dim0_a", min=1, max=10)
        dim0_b = Dim("dim0_b", min=1, max=20)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_b}}
        example_inputs = (a, b)
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    def test_buffer_mutation_1(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.foo = torch.nn.Buffer(torch.randn(4, 4, device=device))

            def forward(self, x):
                self.foo.add_(1)
                return self.foo + x

        example_inputs = (torch.rand(4, 4, device=self.device),)
        self.check_model(Model(self.device), example_inputs)

    def test_non_tensor_input(self):
        class Model(torch.nn.Module):
            def forward(self, a, b, alpha=1.0):
                return torch.add(a, b, alpha=alpha)

        a = torch.randn(10, device=self.device)
        b = torch.randn(10, device=self.device)

        for simdlen in [0, None]:
            with torch._inductor.config.patch({"cpp.simdlen": simdlen}):
                so_path = torch._export.aot_compile(
                    torch.ops.aten.add,
                    args=(a, b),
                    kwargs={"alpha": 2.0},
                )
                kernel_runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)
                res = kernel_runner.run([a, b])
                self.assertTrue(isinstance(res, list))
                self.assertTrue(len(res) == 1)
                self.assertEqual(Model()(a, b, alpha=2.0), res[0])

    def test_buffer_mutation_2(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.foo = torch.nn.Buffer(torch.arange(10, device=device))
                self.bar = torch.nn.Buffer(torch.arange(10, device=device))

            def forward(self, x):
                self.bar.mul_(2)
                self.foo[5] = self.bar[0]
                return x + self.bar, x * self.foo

        example_inputs = (torch.randn(10, device=self.device),)
        self.check_model(Model(self.device), example_inputs)

    @skipIfMsvcCl(
        "OpenMP crashed application on windows"
    )  # TODO: (xuhancn) need to root cause and fix.
    def test_buffer_mutation_3(self):
        class KVCache(torch.nn.Module):
            def __init__(
                self,
                max_batch_size,
                max_seq_length,
                n_heads,
                head_dim,
                dtype=torch.float,
            ):
                super().__init__()
                cache_shape = (max_batch_size, n_heads, max_seq_length, head_dim)
                self.k_cache = torch.nn.Buffer(torch.zeros(cache_shape, dtype=dtype))
                self.v_cache = torch.nn.Buffer(torch.zeros(cache_shape, dtype=dtype))

            def update(self, input_pos, k_val, v_val):
                # input_pos: [S], k_val: [B, H, S, D]
                k_out = self.k_cache
                v_out = self.v_cache
                k_out[:, :, input_pos] = k_val
                v_out[:, :, input_pos] = v_val

                return k_out, v_out

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.kv_cache = KVCache(1, 256, 6, 48)

            def forward(self, inp_pos, k, v):
                self.kv_cache.update(inp_pos, k, v)
                return self.kv_cache.k_cache + 1, self.kv_cache.v_cache / 2

        example_inputs = (
            torch.tensor([0], device=self.device),
            torch.randn(1, 6, 1, 48, device=self.device),
            torch.randn(1, 6, 1, 48, device=self.device),
        )
        model = Model(self.device)
        self.check_model(model, example_inputs)
        self.code_check_count(model, example_inputs, "empty_strided", 2)

    @common_utils.parametrize("runtime_constant_folding", [False, True])
    def test_buffer_mutation_runtime_constant_folding(self, runtime_constant_folding):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cache = torch.nn.Buffer(torch.zeros(4, 8))
                self.steps = torch.nn.Buffer(torch.zeros(8))
                self.weight = torch.nn.Buffer(torch.ones(4, 8))

            def forward(self, x, idx):
                # Reads of both buffers before and after their in-place
                # updates must see the run-time values.
                before = self.steps * 2
                self.steps.add_(1)
                self.cache[idx] = x
                # Computed only from a constant, but then written in place.
                scratch = self.weight * 2
                scratch[idx] = x
                return self.cache * 2 + before + self.steps + scratch

        device = self.device
        list_example_inputs = [
            (torch.randn(1, 8, device=device), torch.tensor([i], device=device))
            for i in (2, 0, 2)
        ]
        self.check_model_with_multiple_inputs(
            Model(),
            list_example_inputs,
            options={
                "aot_inductor.use_runtime_constant_folding": runtime_constant_folding
            },
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_buffer_mutation_4(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer(
                    "_tensor_constant0",
                    torch.randint(1, size=[38], dtype=torch.int64, device="cpu"),
                )

            def forward(self, x):
                return x + self._tensor_constant0.to(x.device)

        example_inputs = (
            torch.randint(1, size=[38], dtype=torch.int64, device=GPU_TYPE),
        )
        torch._export.aot_compile(Model(), example_inputs)

    @skipCUDAIf(True, "Test for x86 backend")
    @skipIfXpu(msg="Test for x86 backend")
    @unittest.skipUnless(IS_X86, "Test for x86 backend")
    @unittest.skipIf(sys.platform == "darwin", "Skip MacOS")
    @unittest.skipIf(IS_FBCODE, "Need newer ideep")
    def test_buffer_mutation_and_force_mmap_weights(self):
        """
        This issue occurs when weight zero point is int64 and aot_inductor.force_mmap_weights is ON.
        The lowering path of qlinear will create a new constant buffer of int32 type for weight zero point,
        and the CodeCache computes the constant buffer size wrong.
        Original PR: https://github.com/pytorch/pytorch/pull/139054
        """
        from torch.testing._internal.common_quantization import (
            _static_quantized_linear_module,
        )

        example_inputs = (torch.randn(32, 16),)
        model = _static_quantized_linear_module(
            N=15, K=16, bias=True, example_input=example_inputs[0]
        )
        model = torch.export.export(model, example_inputs, strict=True).module()
        with (
            config.patch({"freezing": True, "aot_inductor.force_mmap_weights": True}),
            torch.no_grad(),
        ):
            self.check_model(model, example_inputs)

    @_requires_non_mps_gpu
    def test_fallback_mem_leak_fix(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y, idx):
                tmp = x + y
                w = torch.ops.aten.as_strided(tmp, x.shape, x.stride())
                out = torch.ops.aten.index.Tensor(w, [idx])
                return w, out

        example_inputs = (
            torch.randn(4, 1, 4, device=GPU_TYPE),
            torch.randn(4, 1, 4, device=GPU_TYPE),
            torch.randn(4, device=GPU_TYPE) > 0,
        )

        dim0 = Dim("dim0", min=1, max=2048)
        dynamic_shapes = {
            "x": {0: dim0},
            "y": {0: dim0},
            "idx": {0: dim0},
        }
        package_path: str = AOTIRunnerUtil.compile(
            Model(),
            example_inputs,
            dynamic_shapes=dynamic_shapes,
        )
        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        device_interface = get_interface_for_device(GPU_TYPE)
        device: int = device_interface.current_device()
        mem_before = device_interface.memory_allocated(device)
        aot_inductor_module(*example_inputs)
        mem_after = device_interface.memory_allocated(device)
        self.assertEqual(mem_before, mem_after)

        actual = aot_inductor_module(*example_inputs)
        expected = Model()(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @_requires_non_mps_gpu
    def test_proxy_executor_view_arg_no_handle_leak(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        with torch.library._scoped_library("leaktest", "FRAGMENT") as lib:
            torch.library.define(
                "leaktest::add_one",
                "(Tensor a) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl(
                "leaktest::add_one", "CompositeExplicitAutograd", lib=lib
            )
            @torch.library.register_fake("leaktest::add_one", lib=lib)
            def add_one_impl(a: torch.Tensor) -> torch.Tensor:
                return a + 1

            class Model(torch.nn.Module):
                def forward(self, a, b):
                    y = torch.bmm(a, b)
                    # A view with the same layout as the bmm output, so the
                    # proxy executor arg is codegened as a new tensor handle.
                    y = y.unsqueeze(1).transpose(1, 2).reshape(y.shape)
                    return torch.ops.leaktest.add_one(y)

            example_inputs = (
                torch.randn(4, 16, 8, device=self.device),
                torch.randn(4, 8, 16, device=self.device),
            )
            dim0 = Dim("dim0", min=1, max=2048)
            dynamic_shapes = {"a": {0: dim0}, "b": {0: dim0}}
            package_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile,
                Model(),
                example_inputs,
                dynamic_shapes=dynamic_shapes,
            )
            FileCheck().check("aoti_torch_new_tensor_handle").check(
                "aoti_torch_proxy_executor_call_function"
            ).run(code)
            for handle in re.findall(r"AtenTensorHandle (tmp_\w+);", code):
                self.assertIn(f"RAIIAtenTensorHandle({handle})", code)

            aot_inductor_module = torch._inductor.aoti_load_package(package_path)
            device_interface = get_interface_for_device(GPU_TYPE)
            device: int = device_interface.current_device()
            aot_inductor_module(*example_inputs)
            mem_before = device_interface.memory_allocated(device)
            aot_inductor_module(*example_inputs)
            mem_after = device_interface.memory_allocated(device)
            self.assertEqual(mem_before, mem_after)

            actual = aot_inductor_module(*example_inputs)
            expected = Model()(*example_inputs)
            torch.testing.assert_close(actual, expected)

    @_requires_non_mps_gpu
    @requires_multigpu()
    def test_replicate_on_devices(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, w1, w2):
                super().__init__()
                self.w1 = w1
                self.w2 = w2

            def forward(self, x, y):
                a = x * self.w1
                b = y * self.w2
                return a + b

        w1 = torch.randn(10, 10)
        w2 = torch.randn(10, 10)
        inputs = (torch.randn(10, 10), torch.randn(10, 10))
        result_cpu = Model(w1, w2)(*inputs)

        # Compile model with AOTInductor
        device_interface = get_interface_for_device(GPU_TYPE)
        with device_interface.device(0):
            package_path = AOTIRunnerUtil.compile(
                model=Model(
                    w1.to(torch.device(GPU_TYPE, 0)), w2.to(torch.device(GPU_TYPE, 0))
                ),
                example_inputs=tuple(t.to(torch.device(GPU_TYPE, 0)) for t in inputs),
            )

        # Run model on gpu:N
        for i in range(device_interface.device_count()):
            with device_interface.device(i):
                example_inputs = tuple(t.to(torch.device(GPU_TYPE, i)) for t in inputs)
                optimized = torch._inductor.aoti_load_package(package_path)
                result_gpu = optimized(*example_inputs)
            self.assertTrue(same(result_cpu, result_gpu.cpu()))

    @_requires_non_mps_gpu
    @requires_multigpu()
    def test_on_gpu_device1(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        device_interface = get_interface_for_device(GPU_TYPE)
        try:
            device_interface.get_device_properties(1)
        except AssertionError:
            raise unittest.SkipTest("GPU device 1 is not available") from None

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 16)
                self.relu = torch.nn.ReLU()
                self.fc2 = torch.nn.Linear(16, 1)
                self.sigmoid = torch.nn.Sigmoid()

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.fc2(x)
                x = self.sigmoid(x)
                return x

        device = f"{GPU_TYPE}:1"
        model = Model().to(device)
        example_inputs = (torch.randn(8, 10, device=device),)
        expected = model(*example_inputs)

        so_path = AOTIRunnerUtil.legacy_compile(model, example_inputs)
        optimized = AOTIRunnerUtil.legacy_load(device, so_path)
        actual = optimized(*example_inputs)
        torch.testing.assert_close(actual, expected)

    def test_pytree_inputs(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: dict[str, torch.Tensor]):
                device = next(iter(x.values())).device
                add_ = torch.zeros(5, device=device)
                mul_ = torch.ones(5, device=device)
                for v in x.values():
                    add_ += v
                    mul_ *= v

                return [add_, mul_]

        self.check_model(
            M(),
            (
                {
                    "x": torch.ones(5, device=self.device),
                    "y": torch.ones(5, device=self.device),
                },
            ),
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_multigpu()
    def test_non_default_gpu_device(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, x, y):
                return x + torch.nn.functional.linear(y, self.weight)

        weight = torch.randn(10, 10)
        inputs = (torch.randn(10, 10), torch.randn(10, 10))
        result_cpu = Model(weight)(*inputs)

        device_interface = get_interface_for_device(GPU_TYPE)
        with device_interface.device(0), torch.no_grad():
            result_gpu_0 = AOTIRunnerUtil.run(
                Model(weight.to(torch.device(GPU_TYPE, 0))),
                tuple(t.to(torch.device(GPU_TYPE, 0)) for t in inputs),
            )

        with device_interface.device(1), torch.no_grad():
            result_gpu_1 = AOTIRunnerUtil.run(
                Model(weight.to(torch.device(GPU_TYPE, 1))),
                tuple(t.to(torch.device(GPU_TYPE, 1)) for t in inputs),
            )

        self.assertTrue(same(result_cpu, result_gpu_0.cpu()))
        self.assertTrue(same(result_cpu, result_gpu_1.cpu()))

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_multigpu()
    def test_load_package_multiple_gpus(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, x, y):
                return x + torch.nn.functional.linear(y, self.weight)

        weight = torch.randn(10, 10, device=self.device)
        inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model(weight).to(device=self.device)
        result_ref = model(*inputs)

        package_path = AOTIRunnerUtil.compile(model, inputs)

        # Load AOT package on gpu:N
        device_interface = get_interface_for_device(GPU_TYPE)
        for i in range(device_interface.device_count()):
            device = torch.device(GPU_TYPE, i)
            with device_interface.device(i), torch.no_grad():
                model_package = torch._inductor.aoti_load_package(
                    package_path, device_index=i
                )
                inputs_on_device = [input.to(device=device) for input in inputs]
                result_package = model_package(*inputs_on_device)
            self.assertTrue(same(result_ref.cpu(), result_package.cpu()))

    def test_reuse_kernel(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                a = torch.tanh(x)
                b = torch.mm(a, y)
                c = torch.tanh(b)
                d = torch.mm(b, c)
                return d

        example_inputs = (
            torch.randn(87, 87, device=self.device),
            torch.randn(87, 87, device=self.device),
        )
        model = Model()

        # 1e-4 is the tol value used in pytorch/torch/_dynamo/utils.py
        self.check_model(model, example_inputs, atol=1e-4, rtol=1e-4)

        if self.device == "mps":
            self.code_check_count(
                model, example_inputs, "aoti_torch_mps_get_kernel_function(", 1
            )
        elif self.device == GPU_TYPE:
            if config.triton.native_matmul:
                self.code_check_count(
                    model, example_inputs, "triton_red_fused_mm_tanh_0(in_ptr0", 1
                )
            else:
                self.code_check_count(
                    model, example_inputs, "triton_poi_fused_tanh_0 = loadKernel(", 1
                )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_kernel_params_not_stale_across_compiles(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class TwoOutputs(torch.nn.Module):
            def forward(self, x):
                return x * 2.0, x * 3.0

        class OneOutput(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        # Both graphs name their kernel triton_poi_fused_mul_0. Serial compile
        # makes the third compile reuse the kernel object of the first one.
        example_inputs = (torch.randn(64, 128, device=self.device),)
        with config.patch({"compile_threads": 1}):
            for model in (TwoOutputs(), OneOutput(), TwoOutputs()):
                self.check_model(model, example_inputs)

    def test_reuse_kernel_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(48, device=device, dtype=torch.float)
                self.weights = torch.randn(6, 48, 48, device=device, dtype=torch.float)
                self.cst_1 = torch.randn(48, device=device, dtype=torch.float)
                self.weights_1 = torch.randn(
                    6, 48, 48, device=device, dtype=torch.float
                )

            def forward(self, x, y, z):
                dim0 = x.size(1)
                add_0 = z + z
                expand_2 = add_0.expand(-1, -1, 48)
                # [s0, 6, 48]
                mul_3 = add_0 * expand_2
                # [6, s0, 48]
                permute_4 = torch.permute(mul_3, (1, 0, 2))
                # [6, s0, 48]
                bmm_5 = torch.bmm(permute_4, self.weights)
                add_6 = bmm_5 + self.cst
                reshape_7 = torch.reshape(add_6, [6, dim0 * 6, 8])
                # [6*s0, 6, 8]
                permute_8 = torch.permute(reshape_7, (1, 0, 2))
                mul_9 = permute_8 * 0.123
                reshape_10 = torch.reshape(y, [8, dim0 * 6, 4])
                # [6*s0, 8, 4]
                permute_11 = torch.permute(reshape_10, (1, 0, 2))
                bmm_12 = torch.bmm(mul_9, permute_11)

                add_0_1 = z + z
                expand_2_1 = add_0_1.expand(-1, -1, 48)
                # [s0, 6, 48]
                mul_3_1 = add_0_1 * expand_2_1
                # [6, s0, 48]
                permute_4_1 = torch.permute(mul_3_1, (1, 0, 2))
                # [6, s0, 48]
                bmm_5_1 = torch.bmm(permute_4_1, self.weights_1)
                add_6_1 = bmm_5_1 + self.cst_1
                reshape_7_1 = torch.reshape(add_6_1, [6, dim0 * 6, 8])
                # [6*s0, 6, 8]
                permute_8_1 = torch.permute(reshape_7_1, (1, 0, 2))
                mul_9_1 = permute_8_1 * 0.123
                reshape_10_1 = torch.reshape(y, [8, dim0 * 6, 4])
                # [6*s0, 8, 4]
                permute_11_1 = torch.permute(reshape_10_1, (1, 0, 2))
                bmm_12_1 = torch.bmm(mul_9_1, permute_11_1)
                return bmm_12 + bmm_12_1

        x = torch.randn(6, 2, 48, device=self.device, dtype=torch.float)
        y = torch.randn(48, 2, 4, device=self.device, dtype=torch.float)
        z = torch.randn(2, 6, 1, device=self.device, dtype=torch.float)
        dim0 = Dim("dim0", min=1, max=2048)
        dynamic_shapes = {
            "x": {1: dim0},
            "y": {1: dim0},
            "z": {0: dim0},
        }

        example_inputs = (x, y, z)
        model = Model(self.device).to(dtype=torch.float)
        self.check_model(
            model,
            example_inputs,
            dynamic_shapes=dynamic_shapes,
            atol=1e-5,
            rtol=1e-5,
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_fake_tensor_device_validation(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                return x + y

        example_inputs = (torch.randn(10, 10), torch.randn(10, 10))

        # Export on CPU
        exported_program = export(Model(), example_inputs, strict=True)

        # Compile exported model on GPU
        gm = exported_program.graph_module.to(self.device)
        with self.assertRaisesRegex(ValueError, "Device mismatch between fake input"):
            torch._inductor.aot_compile(
                gm, tuple(i.to(self.device) for i in example_inputs)
            )

    def test_consecutive_compiles(self):
        """Test that compilation behaves correctly with cache hits"""

        class TestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return x + 1

        mod = TestModule()
        inp = torch.rand(1)
        mod(inp)
        mod2 = torch.fx.symbolic_trace(mod, concrete_args=[inp])
        so = torch._export.aot_compile(mod2, (inp,))
        if so is None:
            raise AssertionError("Expected aot_compile to return non-None")
        # compile the 2nd time with cache hit
        so = torch._export.aot_compile(mod2, (inp,))
        if so is None:
            raise AssertionError("Expected aot_compile to return non-None (cache hit)")

    def test_normal_functional(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.normal_functional.default(x)

        with config.patch({"fallback_random": True}):
            self.check_model(Model(), (torch.empty(4, 1, 4, 4, device=self.device),))

    def test_empty_graph(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return x

        example_inputs = (torch.randn(8, 4, 4, device=self.device),)
        self.check_model(Model(), example_inputs)

    @unittest.skipIf(IS_FBCODE, "Not runnable in fbcode")
    def test_dup_unbacked_sym_decl(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                abs_1 = torch.ops.aten.abs.default(x)
                lt = torch.ops.aten.lt.Scalar(abs_1, 0.001)
                eq = torch.ops.aten.eq.Scalar(lt, 0)
                index_1 = torch.ops.aten.index.Tensor(x, [eq])
                sin = torch.ops.aten.sin.default(index_1)
                index_2 = torch.ops.aten.index.Tensor(x, [eq])
                div_3 = torch.ops.aten.div.Tensor(sin, index_2)
                return div_3

        example_inputs = (torch.randn(4, 4, 4, 4).to(self.device),)
        self.check_model(Model(), example_inputs)

    # This exercises _eliminate_unbacked path in ShapeEnv
    @unittest.skipIf(IS_FBCODE, "Not runnable in fbcode")
    def test_dup_unbacked_sym_decl_with_refinement(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                abs_1 = torch.ops.aten.abs.default(x)
                lt = torch.ops.aten.lt.Scalar(abs_1, 0.001)
                eq = torch.ops.aten.eq.Scalar(lt, 0)
                index_1 = torch.ops.aten.index.Tensor(x, [eq])
                torch._check(index_1.size(0) == 4**4)
                sin = torch.ops.aten.sin.default(index_1)
                index_2 = torch.ops.aten.index.Tensor(x, [eq])
                div_3 = torch.ops.aten.div.Tensor(sin, index_2)
                return div_3

        example_inputs = (torch.ones(4, 4, 4, 4).to(self.device),)
        self.check_model(Model(), example_inputs)

    def test_run_with_grad_enabled(self):
        class Model(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.ops.aten.addmm(bias, weight, x)

        m = Model().to(device=self.device)
        x = torch.rand(8, 8, device=self.device, requires_grad=True)
        weight = torch.rand(8, 8, device=self.device, requires_grad=True)
        bias = torch.rand(8, device=self.device, requires_grad=True)
        example_inputs = (x, weight, bias)

        expected = m(*example_inputs)
        expected = pytree.tree_leaves(expected)

        # compiler under no_grad
        with torch.no_grad():
            package_path = AOTIRunnerUtil.compile(m, example_inputs)

        # run under grad enabled
        self.assertTrue(torch.is_grad_enabled())

        optimized = torch._inductor.aoti_load_package(package_path)
        actual = optimized(*example_inputs)
        actual = pytree.tree_leaves(actual)

        self.assertTrue(same(actual, expected))

    def test_return_constant(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(5, 5, device=device)

            def forward(self, x):
                a = self.cst.clone()
                return (x, a)

        x = torch.randn(5, device=self.device)
        self.check_model(Model(self.device), (x,))

    def test_return_view_constant(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(5, 5, device=device)

            def forward(self, x):
                a = torch.transpose(self.cst, 0, 1)
                return (x, a)

        x = torch.randn(5, device=self.device)
        self.check_model(Model(self.device), (x,))

    def test_return_non_dense_view_constant(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(8, 12, device=device)

            def forward(self, x):
                # A non-dense view of the constant with strides (1, 12).
                return (x, self.cst[:, :6].t())

        model = Model(self.device)
        example_inputs = (torch.randn(5, device=self.device),)
        self.check_model(model, example_inputs)
        # The output_handles path copies a returned constant with
        # aoti_torch_clone_preserve_strides, so the output keeps the eager
        # strides. The arrayref variants are covered in test_aot_inductor_arrayref.py.
        if not (self.allow_stack_allocation or self.use_minimal_arrayref_interface):
            with torch.no_grad():
                actual = AOTIRunnerUtil.run(model, example_inputs)
                expected = model(*example_inputs)
            self.assertFalse(expected[1].is_contiguous())
            self.assertEqual(actual[1], expected[1])
            self.assertEqual(actual[1].stride(), expected[1].stride())

    def test_constant_folding_return_non_dense_view(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.randn(8, 12, device=device)

            def forward(self, x):
                # Folds to a constant; the output is a non-dense view of it.
                return (x + 1, (self.w * 2)[:, :6].t())

        model = Model(self.device)
        example_inputs = (torch.randn(5, device=self.device),)
        with config.patch({"aot_inductor.use_runtime_constant_folding": True}):
            self.check_model(model, example_inputs)
            # See test_return_non_dense_view_constant.
            if not (self.allow_stack_allocation or self.use_minimal_arrayref_interface):
                with torch.no_grad():
                    actual = AOTIRunnerUtil.run(model, example_inputs)
                    expected = model(*example_inputs)
                self.assertFalse(expected[1].is_contiguous())
                self.assertEqual(actual[1], expected[1])
                self.assertEqual(actual[1].stride(), expected[1].stride())

    def test_return_view_constant_lite_mode(self):
        # The transpose falls back to ATen, so the output aliases the constant
        # through an ExternKernel rather than an IR view.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(5, 5, device=device)

            def forward(self, x):
                return (x, torch.transpose(self.cst, 0, 1))

        x = torch.randn(5, device=self.device)
        with config.patch(torch._inductor.lite_mode_options):
            _, code = run_and_get_cpp_code(self.check_model, Model(self.device), (x,))
        # check_model only notices a missing clone if the freed constant's
        # memory gets overwritten. Minimal arrayref emits a dense clone in each
        # of its two wrapper bodies; other paths preserve strides.
        if self.use_minimal_arrayref_interface:
            pat, expected = r"aoti_torch_clone\(buf\d+, &cached_output_\d+_tmp\)", 2
        else:
            pat = r"aoti_torch_clone_preserve_strides\(buf\d+, &output_handles\[1\]\)"
            expected = 1
        self.assertEqual(len(re.findall(pat, code)), expected)

    def test_profile_benchmark_harness(self):
        batch_size = 32
        seq_length = 50
        hidden_size = 768

        def create_test_fn():
            def test_fn():
                inp = torch.randn(
                    batch_size, seq_length, hidden_size, device=self.device
                )
                weight = torch.randn(hidden_size, hidden_size, device=self.device)
                matmul_output = inp @ weight
                torch.nn.LayerNorm(hidden_size, device=self.device)(matmul_output)
                return True

            return test_fn

        fn = torch.compile(
            options={"profile_bandwidth_output": "foo", "benchmark_harness": False}
        )(create_test_fn())
        fn()

    def test_with_profiler(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        with config.patch({"profile_bandwidth": "1", "profile_bandwidth_regex": ""}):
            self.check_model(Model(), example_inputs)

    def test_with_no_triton_profiler(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.permute(x, (1, 0))

        example_inputs = (torch.randn(10, 10, device=self.device),)
        with config.patch({"profile_bandwidth": "1", "profile_bandwidth_regex": ""}):
            self.check_model(Model(), example_inputs)

    def test_repeat_output(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                y = torch.sin(x)
                return y, y

        example_inputs = (torch.randn(3, 10, device=self.device),)
        self.check_model(Model(), example_inputs)

    @parametrize("op", ["max", "topk", "frexp"])
    @parametrize("strict", [False, True])
    def test_structseq_output(self, op, strict):
        class Model(torch.nn.Module):
            def forward(self, x):
                if op == "max":
                    return torch.max(x, dim=0)
                if op == "topk":
                    return torch.topk(x, 2)
                return torch.frexp(x)

        model = Model()
        x = torch.randn(4, 5, device=self.device)
        expected = model(x)
        ep = torch.export.export(model, (x,), strict=strict)
        with tempfile.TemporaryDirectory() as directory:
            package = torch._inductor.aoti_compile_and_package(
                ep, package_path=os.path.join(directory, "model.pt2")
            )
            loaded = AOTIRunnerUtil.load_package(package)
            actual = loaded(x)
        self.assertIs(type(actual), type(expected))
        self.assertEqual(actual, expected)

    @skip_if_device(lambda device: device not in ["cuda", "xpu"], "requires CUDA/XPU")
    def test_repeated_calling(self):
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("requires CUDA/XPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.sin(x)

        example_inputs = (torch.randn(10, 10, device=self.device),)
        optimized = torch._inductor.aoti_load_package(
            torch._inductor.aoti_compile_and_package(
                torch.export.export(Model(), example_inputs, strict=True)
            )
        )
        expected = torch.sin(example_inputs[0])

        # Warm up to trigger any one-time allocations
        result = optimized(*example_inputs)
        torch.accelerator.synchronize()

        mem_before = torch.accelerator.memory_allocated()
        for _ in range(10):
            result = optimized(*example_inputs)
        torch.accelerator.synchronize()
        mem_after = torch.accelerator.memory_allocated()

        self.assertEqual(result, expected)
        self.assertEqual(mem_before, mem_after)

    def test_view_outputs(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                y = torch.sin(x)
                y_same_size = y.view(*y.shape)
                y_diff_size = y.view(1, *y.shape)
                return y, y_same_size, y_diff_size

        example_inputs = (torch.randn(3, 10, device=self.device),)
        self.check_model(Model(), example_inputs)

    @skip_if_no_torchvision
    def test_missing_cubin(self):
        from torchvision.models.resnet import Bottleneck, ResNet

        class Model(ResNet):
            def __init__(self) -> None:
                super().__init__(
                    block=Bottleneck,
                    layers=[3, 4, 6, 3],
                    replace_stride_with_dilation=[False, False, True],
                    norm_layer=None,
                )

            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                f1 = x
                x = self.maxpool(x)
                x = self.layer1(x)
                f2 = x
                x = self.layer2(x)
                f3 = x
                x = self.layer3(x)
                x = self.layer4(x)
                f4 = x
                return [f1, f2, f3, f4]

        # Call eval() here so that batch_norm won't update the running stats
        # Use float64 to avoid numeric difference failure
        dtype = highest_precision_float(self.device)
        model = Model().to(device=self.device, dtype=dtype).eval()
        example_inputs = (torch.randn(4, 3, 64, 64, device=self.device, dtype=dtype),)
        self.check_model(model, example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_next_power_of_2(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, a, b, lengths):
                n_elements = a.numel()
                out = torch.empty_like(a)
                max_len = int(lengths.max())
                scaling_factor = triton.next_power_of_2(max_len)
                add_kernel_with_scaling[(n_elements,)](
                    a,
                    b,
                    out,
                    n_elements,
                    scaling_factor,
                    BLOCK_SIZE=16,
                )
                return out

        example_inputs = (
            torch.randn(2, device=self.device),
            torch.randn(2, device=self.device),
            torch.arange(end=4, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @common_utils.parametrize("minmax", [min, max])
    @skipIfWindowsXPU(msg="crash on Windows XPU.")
    def test_sympy_cpp_printer_min_max(self, minmax):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, a, b, ranks):
                n_elements = a.numel()
                out = torch.empty_like(a)
                backed = a.size(0)
                unbacked = int(ranks.max())
                scaling_factor = minmax(backed, unbacked, 100)
                add_kernel_with_scaling[(n_elements,)](
                    a,
                    b,
                    out,
                    n_elements,
                    scaling_factor,
                    BLOCK_SIZE=16,
                )
                return out

        example_inputs = (
            torch.randn(16, device=self.device),
            torch.randn(16, device=self.device),
            torch.arange(end=4, device=self.device, dtype=torch.int16),
        )
        torch._dynamo.mark_dynamic(example_inputs[0], 0)
        torch._dynamo.mark_dynamic(example_inputs[1], 0)
        self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    @common_utils.parametrize("grid_type", [1, 2, 3])
    @common_utils.parametrize("num_dims", [1, 2])
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("autotune", [False, True])
    def test_triton_kernel(self, grid_type, num_dims, dynamic, autotune):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                output = torch.zeros_like(x)
                if autotune and num_dims == 2:
                    x_elements = output.size()[0]
                    y_elements = output.size()[1]
                else:
                    n_elements = output.numel()

                # Select grid
                if autotune and num_dims == 2:
                    if grid_type == 1:
                        grid = (x_elements, y_elements)
                    elif grid_type == 2:
                        grid = lambda meta: (  # noqa: E731
                            triton.cdiv(x_elements, meta["BLOCK_SIZE_X"]),
                            triton.cdiv(y_elements, meta["BLOCK_SIZE_Y"]),
                        )
                    else:

                        def grid_fn(meta):
                            return (
                                triton.cdiv(x_elements, meta["BLOCK_SIZE_X"]),
                                triton.cdiv(y_elements, meta["BLOCK_SIZE_Y"]),
                            )

                        grid = grid_fn
                else:
                    if grid_type == 1:
                        grid = (n_elements,)
                    elif grid_type == 2:
                        grid = lambda meta: (  # noqa: E731
                            triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
                        )
                    else:

                        def grid_fn(meta):
                            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

                        grid = grid_fn

                # Select kernel
                if autotune:
                    if num_dims == 1:
                        add_kernel_autotuned[grid](x, y, output, n_elements)
                    else:
                        add_kernel_2d_autotuned[grid](
                            x, y, output, x_elements, y_elements
                        )
                else:
                    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=16)
                return output

        dims = [10] * num_dims
        x = torch.randn(*dims, device=self.device)
        y = torch.randn(*dims, device=self.device)
        dynamic_shapes = []
        if dynamic:
            dim0_x = Dim("dim0_x", min=1, max=10)
            dim0_y = Dim("dim0_y", min=1, max=10)
            dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_y}}
        self.check_model(Model(), (x, y), dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_dynamic_shape_with_div(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.jit
        def pass_kernel(x, num):
            pass

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                num = x.numel() // 4

                grid = lambda meta: (triton.cdiv(num, 16),)  # noqa: E731
                pass_kernel[grid](x, num)
                return x

        x = torch.randn(10, device=self.device)
        dim0_x = Dim("dim0_x", min=1, max=10)
        dynamic_shapes = {"x": {0: dim0_x}}
        self.check_model(Model(), (x,), dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_reinterpret_view(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.jit
        def pass_kernel(x, y):
            pass

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                out = torch.zeros_like(x[:, 4:])
                # the slicing below creates two ReinterpretView
                # instances: with offset=3 and offset=4
                add_kernel[(10,)](
                    in_ptr0=x[:, 3:-1],
                    in_ptr1=x[:, 4:],
                    out_ptr=out,
                    n_elements=160,
                    BLOCK_SIZE=16,
                )
                return out

        example_inputs = (torch.randn(10, 20, device=self.device),)
        self.check_model(Model(), example_inputs)

    def test_triton_kernel_oversized_shared_mem(self):
        # Some devices (sm_107) allow more shared memory per block than the
        # opt-in limit, only in the oversized shared memory mode. Triton compiles
        # against the larger limit, so the generated loadKernel must enable that
        # mode for such kernels.
        if self.device != GPU_TYPE or GPU_TYPE != "cuda" or torch.version.hip:
            raise unittest.SkipTest("requires a CUDA GPU")
        device_index = torch.device(self.device).index or 0
        opt_in = torch.cuda.get_device_properties(
            device_index
        ).shared_memory_per_block_optin
        oversized = triton.runtime.driver.active.utils.get_device_properties(
            device_index
        )["max_shared_mem"]
        if oversized <= opt_in:
            raise unittest.SkipTest("No oversized shared memory on this device")

        @triton.jit
        def matmul_kernel(
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
        ):
            offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
            b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for _ in range(0, K, BLOCK_K):
                acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * N
            c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
            tl.store(c_ptrs, acc.to(tl.bfloat16))

        # Four pipeline stages of 128x128 bf16 A and B tiles need about 256 KiB.
        meta = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128}
        launch = {"num_warps": 8, "num_stages": 4}
        M = N = K = 512
        grid = (M // 128, N // 128)
        a = torch.randn(M, K, device=self.device, dtype=torch.bfloat16)
        b = torch.randn(K, N, device=self.device, dtype=torch.bfloat16)
        c = torch.empty(M, N, device=self.device, dtype=torch.bfloat16)
        shared = matmul_kernel[grid](a, b, c, M, N, K, **meta, **launch).metadata.shared
        if not opt_in < shared <= oversized:
            raise unittest.SkipTest(
                f"Kernel uses {shared} B of shared memory, not between the "
                f"opt-in ({opt_in} B) and oversized ({oversized} B) limits"
            )
        matmul = triton.autotune(configs=[triton.Config(meta, **launch)], key=[])(
            matmul_kernel
        )

        class Model(torch.nn.Module):
            def forward(self, a, b):
                c = torch.empty(M, N, device=a.device, dtype=torch.bfloat16)
                matmul[grid](a, b, c, M, N, K)
                return c

        self.check_model(Model(), (a, b))

    # The dual-wrapper run passes launch parameters through config macros.
    @requires_autotune_at_compile_time
    def test_triton_kernel_static_lds_shared_mem(self):
        # A kernel whose LDS is static is loaded and launched with no dynamic
        # LDS; otherwise with all of metadata.shared.
        if self.device != GPU_TYPE or not torch.version.hip:
            raise unittest.SkipTest("requires a ROCm GPU")

        @triton.jit
        def matmul_kernel(
            a_ptr,
            b_ptr,
            c_ptr,
            K,
            N,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
        ):
            offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
            b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for _ in range(0, K, BLOCK_K):
                acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * N
            c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
            tl.store(c_ptrs, acc.to(tl.float16))

        meta = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}
        launch = {"num_warps": 4, "num_stages": 2}
        M = N = K = 256
        grid = (M // 64, N // 64)
        a = torch.randn(M, K, device=self.device, dtype=torch.float16)
        b = torch.randn(K, N, device=self.device, dtype=torch.float16)
        c = torch.empty(M, N, device=self.device, dtype=torch.float16)
        compiled = matmul_kernel[grid](a, b, c, K, N, **meta, **launch)
        shared = compiled.metadata.shared
        self.assertGreater(shared, 0)
        static = hip_kernel_uses_static_lds(compiled.asm, shared)
        listing = _AMDHSA_STATIC_LDS.search(compiled.asm["amdgcn"])
        self.assertIsNotNone(listing)
        static_lds = int(listing[1])
        self.assertEqual(_hsaco_static_lds(compiled.asm["hsaco"]), static_lds)
        self.assertEqual(static, _uses_static_amd_lds() and static_lds >= shared)
        expected = 0 if static else shared
        matmul = triton.autotune(configs=[triton.Config(meta, **launch)], key=[])(
            matmul_kernel
        )

        class Model(torch.nn.Module):
            def forward(self, a, b):
                c = torch.empty(M, N, device=a.device, dtype=torch.float16)
                matmul[grid](a, b, c, K, N)
                return c

        _, code = run_and_get_cpp_code(self.check_model, Model(), (a, b))
        FileCheck().check(f'"matmul_kernel", {expected}').check(
            f", {launch['num_warps']}, {expected}, kernel_args_"
        ).run(code)

    @decorateIf(
        unittest.skip("requires triton.tools.tensor_descriptor TMA support"),
        lambda params: params["tma_version"] == "new"
        and (not has_triton_tensor_descriptor_host_tma()),
    )
    @decorateIf(
        unittest.skip("requires triton.tools.experimental_descriptor TMA support"),
        lambda params: params["tma_version"] == "old"
        and (not has_triton_experimental_host_tma()),
    )
    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_cuda_tma
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    def test_triton_kernel_tma_descriptor_1d(self, dynamic, tma_version):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")

        kernel = (
            add_kernel_with_tma_1d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_1d_old_api
        )

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                BLOCK_SIZE = 256
                out = torch.zeros_like(a)
                n_elements = out.numel()

                desc_a, desc_b, desc_out = (
                    create_tensor_descriptor_shim(
                        t, [BLOCK_SIZE], new_api=(tma_version == "new")
                    )
                    for t in (a, b, out)
                )

                grid = lambda meta: (  # noqa: E731
                    triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
                )
                kernel[grid](
                    desc_a,
                    desc_b,
                    desc_out,
                    BLOCK_SIZE=BLOCK_SIZE,
                )

                return out

        a = torch.randn(301, device=self.device)
        b = torch.randn(301, device=self.device)
        example_inputs = (a, b)

        dynamic_shapes = None
        if dynamic:
            dim0_ab = Dim("s0", min=2, max=1024)
            dynamic_shapes = {
                "a": {0: dim0_ab, 1: None},
                "b": {0: dim0_ab, 1: None},
            }

        self.check_model(
            Model(),
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
        )

    @decorateIf(
        unittest.skip("requires triton.tools.tensor_descriptor TMA support"),
        lambda params: params["tma_version"] == "new"
        and (not has_triton_tensor_descriptor_host_tma()),
    )
    @decorateIf(
        unittest.skip("requires triton.tools.experimental_descriptor TMA support"),
        lambda params: params["tma_version"] == "old"
        and (not has_triton_experimental_host_tma()),
    )
    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_cuda_tma
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("tma_version", ["new", "old"])
    @common_utils.parametrize("autotune_with_sample_inputs", [False, True])
    def test_triton_kernel_tma_descriptor_2d(
        self, dynamic, tma_version, autotune_with_sample_inputs
    ):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")
        if tma_version == "new" and not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")
        if tma_version == "old" and not has_triton_experimental_host_tma():
            self.skipTest("requires triton.tools.experimental_descriptor TMA support")
        lazy_autotune = config.triton.autotune_at_compile_time is False
        if autotune_with_sample_inputs and lazy_autotune:
            self.skipTest("requires triton.autotune_at_compile_time=True")

        kernel = (
            add_kernel_with_tma_2d_new_api
            if tma_version == "new"
            else add_kernel_with_tma_2d_old_api
        )

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                BLOCK_SIZE_X = 16
                BLOCK_SIZE_Y = 32
                out = torch.zeros_like(a)
                x_size, y_size = out.size()

                desc_a, desc_b, desc_out = (
                    create_tensor_descriptor_shim(
                        t,
                        [BLOCK_SIZE_X, BLOCK_SIZE_Y],
                        new_api=(tma_version == "new"),
                    )
                    for t in (a, b, out)
                )

                grid = lambda meta: (  # noqa: E731
                    triton.cdiv(x_size, meta["BLOCK_SIZE_X"]),
                    triton.cdiv(y_size, meta["BLOCK_SIZE_Y"]),
                )
                kernel[grid](
                    desc_a,
                    desc_b,
                    desc_out,
                    BLOCK_SIZE_X=BLOCK_SIZE_X,
                    BLOCK_SIZE_Y=BLOCK_SIZE_Y,
                )

                return out

        a = torch.randn((25, 16), device=self.device)
        b = torch.randn((25, 16), device=self.device)
        example_inputs = (a, b)

        dynamic_shapes = None
        if dynamic:
            dim0_ab = Dim("s0", min=2, max=1024)
            dynamic_shapes = {
                "a": {0: dim0_ab, 1: None},
                "b": {0: dim0_ab, 1: None},
            }

        orig_stable = PythonWrapperCodegen._generate_tma_descriptor_call_stable
        autotune_tensor_refs: list[str | None] = []

        def record_stable(self, desc, apply_size_hints=False, tensor_ref=None):
            # apply_size_hints=True only when emitting the compile-time autotune block.
            if apply_size_hints:
                autotune_tensor_refs.append(tensor_ref)
            return orig_stable(self, desc, apply_size_hints, tensor_ref=tensor_ref)

        with (
            config.patch(
                "triton.autotune_with_sample_inputs", autotune_with_sample_inputs
            ),
            patch.object(
                PythonWrapperCodegen,
                "_generate_tma_descriptor_call_stable",
                record_stable,
            ),
        ):
            self.check_model(
                Model(),
                example_inputs=example_inputs,
                dynamic_shapes=dynamic_shapes,
            )

        if lazy_autotune or tma_version == "old":
            return
        # The sample-input path passes tensor_ref=_REAL_AUTOTUNE_INPUT_<i>; the
        # synthetic path passes None and resolves the generated buffer itself.
        self.assertEqual(len(autotune_tensor_refs), 3, autotune_tensor_refs)
        for ref in autotune_tensor_refs:
            if autotune_with_sample_inputs:
                self.assertTrue(
                    ref is not None and ref.startswith("_REAL_AUTOTUNE_INPUT_"), ref
                )
            else:
                self.assertIsNone(ref)

    @unittest.skipIf(
        not has_triton_tensor_descriptor_host_tma(),
        "requires triton.tools.tensor_descriptor TMA support",
    )
    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_cuda_tma
    @requires_autotune_at_compile_time
    def test_triton_kernel_tma_descriptors_on_one_tensor_autotune_with_sample_inputs(
        self,
    ):
        # Two descriptors over one captured input, with different block shapes,
        # must not share a variable in the compile-time autotune block.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")
        if not has_triton_tensor_descriptor_host_tma():
            self.skipTest("requires triton.tools.tensor_descriptor TMA support")

        @triton.jit
        def copy_kernel(
            full_desc,
            half_desc,
            out_full_desc,
            out_half_desc,
            BLOCK_SIZE_X: "tl.constexpr",
            BLOCK_SIZE_Y: "tl.constexpr",
        ):
            x = tl.program_id(axis=0) * BLOCK_SIZE_X
            y = tl.program_id(axis=1) * BLOCK_SIZE_Y
            half: tl.constexpr = BLOCK_SIZE_Y // 2
            tl.store_tensor_descriptor(
                out_full_desc, [x, y], tl.load_tensor_descriptor(full_desc, [x, y])
            )
            tl.store_tensor_descriptor(
                out_half_desc, [x, y], tl.load_tensor_descriptor(half_desc, [x, y])
            )
            tl.store_tensor_descriptor(
                out_half_desc,
                [x, y + half],
                tl.load_tensor_descriptor(half_desc, [x, y + half]),
            )

        class Model(torch.nn.Module):
            def forward(self, a):
                BLOCK_SIZE_X = 16
                BLOCK_SIZE_Y = 32
                out_full = torch.empty_like(a)
                out_half = torch.empty_like(a)
                x_size, y_size = a.size()
                descs = [
                    create_tensor_descriptor_shim(t, block_shape, new_api=True)
                    for t, block_shape in (
                        (a, [BLOCK_SIZE_X, BLOCK_SIZE_Y]),
                        (a, [BLOCK_SIZE_X, BLOCK_SIZE_Y // 2]),
                        (out_full, [BLOCK_SIZE_X, BLOCK_SIZE_Y]),
                        (out_half, [BLOCK_SIZE_X, BLOCK_SIZE_Y // 2]),
                    )
                ]
                grid = (
                    triton.cdiv(x_size, BLOCK_SIZE_X),
                    triton.cdiv(y_size, BLOCK_SIZE_Y),
                )
                copy_kernel[grid](
                    *descs, BLOCK_SIZE_X=BLOCK_SIZE_X, BLOCK_SIZE_Y=BLOCK_SIZE_Y
                )
                return out_full, out_half

        from torch._inductor.codegen.wrapper import PythonWrapperCodegen

        autotune_code = []
        generate_and_run = PythonWrapperCodegen.generate_and_run_autotune_block

        def capture_autotune_block(wrapper):
            autotune_code.append(wrapper.kernel_autotune_calls.getvalue())
            return generate_and_run(wrapper)

        a = torch.randn((32, 64), device=self.device)

        with (
            config.patch(
                {
                    "triton.autotune_with_sample_inputs": True,
                    "force_disable_caches": True,
                }
            ),
            unittest.mock.patch.object(
                PythonWrapperCodegen,
                "generate_and_run_autotune_block",
                capture_autotune_block,
            ),
        ):
            self.check_model(Model(), example_inputs=(a,))

        # The model's own launch is correct either way; only the autotune block
        # shows whether each descriptor parameter got its own block shape.
        code = "\n".join(autotune_code)
        match = re.search(r"copy_kernel_\d+\.run\((\w+), (\w+),", code)
        self.assertIsNotNone(match, code)
        full, half = match.groups()
        self.assertNotEqual(full, half)
        FileCheck().check(f"{full} = ").check_same("(16, 32)").run(code)
        FileCheck().check(f"{half} = ").check_same("(16, 16)").run(code)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_sympy_expr_arg(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, e):
                sympy_expr = max(1, e.item())
                out = torch.zeros_like(x)
                add_kernel[(1,)](
                    in_ptr0=x,
                    in_ptr1=x,
                    out_ptr=out,
                    n_elements=sympy_expr,
                    BLOCK_SIZE=1,
                )
                return out

        NUMEL = 64
        inputs = (
            torch.randn(NUMEL, device=self.device),
            torch.tensor(NUMEL, device=self.device),
        )
        self.check_model(Model(), inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_sympy_fn_like_arg(self):
        # This test should hit sympy.expand("sqrt") which crashes with
        # AttributeError: 'function' object has no attribute 'expand'.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x):
                out = torch.zeros_like(x)
                add_kernel_with_optional_param[1,](
                    in_ptr0=x,
                    in_ptr1=x,
                    out_ptr=out,
                    n_elements=x.numel(),
                    BLOCK_SIZE=1,
                    ARGS_PASSED="sqrt",  # sqrt is a valid sympy fn
                )
                return out

        inputs = (torch.randn(4, device=self.device),)
        self.check_model(Model(), inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_with_none_input(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                n_elements = x.size()[0]
                BLOCK_SIZE = 1024

                output_wo_y = torch.empty_like(x)
                output_with_y = torch.empty_like(x)

                add_kernel_with_optional_param[(1,)](
                    x,
                    None,
                    output_wo_y,
                    n_elements,
                    ARGS_PASSED="one",
                    BLOCK_SIZE=BLOCK_SIZE,
                )
                add_kernel_with_optional_param[(1,)](
                    x,
                    y,
                    output_with_y,
                    n_elements,
                    ARGS_PASSED="two",
                    BLOCK_SIZE=BLOCK_SIZE,
                )

                return 2.71 * output_wo_y + 3.14 * output_with_y

        example_inputs = (
            torch.randn(1023, device=self.device),
            torch.randn(1023, device=self.device),
        )

        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_equal_to_1_arg(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.empty_like(x)
                n_elements = x.numel()
                add_kernel[(n_elements,)](x, y, out, n_elements, BLOCK_SIZE=16)
                return out

        example_inputs = (
            torch.randn(1, device=self.device),
            torch.randn(1, device=self.device),
        )

        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_with_none_inputs_and_equal_to_1_arg(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                n_elements = x.size()[0]
                BLOCK_SIZE = 1024
                out1 = torch.empty_like(x)
                out2 = torch.empty_like(x)
                # Run the same kernel multiple times to test the optimization
                # of removing None arguments and then update the indices of
                # equal_to_1 arguments. The None arguments need to be before
                # the equal_to_1 arguments
                add_kernel_with_none_param_and_equal_to_1_arg[(1,)](
                    x,
                    None,
                    out1,
                    n_elements,
                    x.stride(0),  # equal to 1
                    ARGS_PASSED="one",
                    BLOCK_SIZE=BLOCK_SIZE,
                )
                add_kernel_with_none_param_and_equal_to_1_arg[(1,)](
                    2.71 * out1,
                    None,
                    out2,
                    n_elements,
                    x.stride(0),  # equal to 1
                    ARGS_PASSED="one",
                    BLOCK_SIZE=BLOCK_SIZE,
                )
                return out2

        example_inputs = (torch.randn(1023, device=self.device),)
        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @common_utils.parametrize("dynamic", [False, True])
    def test_triton_kernel_equal_to_1_float_arg(self, dynamic):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.empty_like(x)
                n_elements = x.numel()
                scaling_factor = (n_elements**0) / 1.0
                add_kernel_with_scaling[(n_elements,)](
                    x,
                    y,
                    out,
                    n_elements,
                    scaling_factor,
                    BLOCK_SIZE=16,
                )
                return out

        dynamic_shapes = None
        if dynamic:
            dim0_xy = Dim("s0", min=2, max=1024)
            dynamic_shapes = {
                "x": {0: dim0_xy},
                "y": {0: dim0_xy},
            }
        example_inputs = (
            torch.randn(2, device=self.device),
            torch.randn(2, device=self.device),
        )
        self.check_model(
            Model(),
            example_inputs,
            dynamic_shapes=dynamic_shapes,
        )

    @_requires_non_mps_gpu
    @common_utils.parametrize("threshold", [float("inf"), float("-inf"), float("nan")])
    def test_triton_kernel_inf_float_arg(self, threshold):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        @triton.jit
        def clamp_kernel(
            in_ptr, out_ptr, threshold, n_elements, BLOCK_SIZE: "tl.constexpr"
        ):
            pid = tl.program_id(0)
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr + offsets, mask=mask)
            out = tl.where(x > threshold, threshold, x)
            tl.store(out_ptr + offsets, out, mask=mask)

        class Model(torch.nn.Module):
            def __init__(self, t):
                super().__init__()
                self.t = t

            def forward(self, x):
                out = torch.empty_like(x)
                n = x.numel()
                clamp_kernel[(n,)](x, out, self.t, n, BLOCK_SIZE=16)
                return out

        example_inputs = (torch.randn(16, device=self.device),)
        self.check_model(Model(threshold), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_weird_param_order(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                out = torch.empty_like(x)
                add_kernel_autotuned_weird_param_order[16,](
                    in_ptr0=x,
                    in_ptr1=x,
                    n_elements=x.numel(),
                    out_ptr=out,
                )
                return out

        x = torch.randn(16, 16, device=self.device)
        self.check_model(Model(), (x,))

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @skipIfWindowsXPU(msg="crash on Windows XPU.")
    def test_triton_kernel_dynamic_grid(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        import math

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y, n_elements_tensor):
                output = torch.zeros_like(x)
                n_elements_symint = n_elements_tensor.item()
                n_elements = x.numel()

                def grid(meta):
                    n_elements_complicated = n_elements_symint // 1.0
                    return (math.trunc(n_elements_complicated / meta["BLOCK_SIZE"]),)

                add_kernel_autotuned[grid](
                    x,
                    y,
                    output,
                    n_elements,
                )

                return output

        x = torch.randn(128, device=self.device)
        y = torch.randn(128, device=self.device)
        n_elem = torch.tensor(128)
        dim0_x = Dim("dim0_x", min=8, max=256)
        dim0_y = Dim("dim0_y", min=8, max=256)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_y}, "n_elements_tensor": {}}
        self.check_model(Model(), (x, y, n_elem), dynamic_shapes=dynamic_shapes)

    def test_shifted_constraint_ranges(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                x: torch.Tensor,
                y: torch.Tensor,
            ):
                torch._check(y.size(0) == x.size(0) + 1)
                return x.sum(0) + y.sum(0)

        a = torch.randn((4, 5), device=self.device)
        b = torch.randn((5, 5), device=self.device)
        dim0_x = Dim("dim0_x", min=2, max=1024)
        dim0_y = dim0_x + 1
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_y}}
        self.check_model(
            Model(),
            (a, b),
            dynamic_shapes=dynamic_shapes,
        )

    def test_scatter_fallback(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                inp: torch.Tensor,
                index: torch.Tensor,
                src: torch.Tensor,
            ):
                return torch.scatter(inp, 1, index, src)

        inputs = (
            torch.ones((3, 5), device=self.device, dtype=torch.int64),
            torch.tensor([[0, 1, 2, 0]], device=self.device, dtype=torch.int64),
            torch.zeros((2, 5), device=self.device, dtype=torch.int64),
        )

        self.check_model(Model(), inputs)

    def test_scatter_reduce_fallback(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                inp: torch.Tensor,
                index: torch.Tensor,
                src: torch.Tensor,
            ):
                return torch.scatter_reduce(inp, 0, index, src, reduce="sum")

        inputs = (
            torch.tensor([1, 10, 100, 1000], device=self.device, dtype=torch.int64),
            torch.tensor([0, 1, 0, 1, 2, 1], device=self.device, dtype=torch.int64),
            torch.tensor([1, 2, 3, 4, 5, 6], device=self.device, dtype=torch.int64),
        )

        self.check_model(Model(), inputs)

    def test_index_put_fallback(self):
        # index_put falls back in the deterministic mode
        with DeterministicGuard(True):

            class Model(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()

                def forward(
                    self,
                    self_tensor: torch.Tensor,
                    indices: tuple[torch.Tensor],
                    values: torch.Tensor,
                ):
                    return torch.index_put(
                        self_tensor, indices, values, accumulate=True
                    )

            inputs = (
                torch.ones(4, device=self.device, dtype=torch.int64),
                (torch.tensor([1, 1, 2, 2], device=self.device, dtype=torch.bool),),
                torch.ones(4, device=self.device, dtype=torch.int64),
            )

            self.check_model(Model(), inputs)

    def test_scatter_fallback_error_code_check(self):
        # On GPU, scatter falls back to the aoti_torch_*_scatter c-shim; that
        # call must be wrapped in AOTI_TORCH_ERROR_CODE_CHECK, otherwise a shim
        # failure (e.g. setStorage on an empty self) is silently swallowed and
        # the model returns a wrong result instead of raising. (On CPU, scatter
        # is lowered to a C++ kernel, so there is no shim call to check.)
        class Model(torch.nn.Module):
            def forward(self, inp, index, src):
                return torch.scatter(inp, 1, index, src)

        inputs = (
            torch.ones((3, 5), device=self.device, dtype=torch.int64),
            torch.tensor([[0, 1, 2, 0]], device=self.device, dtype=torch.int64),
            torch.zeros((2, 5), device=self.device, dtype=torch.int64),
        )
        _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, Model(), inputs)
        if self.device == GPU_TYPE:
            FileCheck().check_regex(
                r"AOTI_TORCH_ERROR_CODE_CHECK\(aoti_torch_\w+_scatter"
            ).run(code)

    def test_index_put_fallback_error_code_check(self):
        # Same invariant as test_scatter_fallback_error_code_check, for the
        # index_put fallback shim call.
        with DeterministicGuard(True):

            class Model(torch.nn.Module):
                def forward(self, self_tensor, indices, values):
                    return torch.index_put(
                        self_tensor, indices, values, accumulate=True
                    )

            inputs = (
                torch.ones(4, device=self.device, dtype=torch.int64),
                (torch.tensor([1, 1, 2, 2], device=self.device, dtype=torch.bool),),
                torch.ones(4, device=self.device, dtype=torch.int64),
            )
            _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, Model(), inputs)
            FileCheck().check_regex(
                r"AOTI_TORCH_ERROR_CODE_CHECK\(aoti_torch_\w*index_put"
            ).run(code)

    def test_narrow_fallback(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, inp: torch.Tensor, dim: int, start: int, length: int):
                return torch.ops.aten.narrow(inp, dim, start, length)

        inputs = (torch.rand((3, 4), device=self.device), 0, 0, 2)

        self.check_model(Model(), inputs)

    def test_pad_fallback(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                inp: torch.Tensor,
                pad: tuple[int, ...],
            ):
                return torch.ops.aten.pad(inp, pad)

        inputs = (torch.rand((3, 3, 4, 2), device=self.device), (0, 1, 2, 1, 3, 3))

        self.check_model(Model(), inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "Mixed-device test requires GPU")
    def test_cross_device_fill_tensor_shim(self):
        class Model(torch.nn.Module):
            def forward(self, x, value):
                return torch.ops.aten.fill.Tensor(x, value)

        inputs = (
            torch.empty(16, dtype=torch.float16, device=self.device),
            torch.tensor(1.5),
        )
        _, code = run_and_get_cpp_code(self.check_model, Model(), inputs)
        self.assertIn(f"aoti_torch_{self.device}_fill_Tensor(", code)
        self.assertNotIn("aoti_torch_proxy_executor_call_function(", code)

    def test_fill__fallback(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, inp: torch.Tensor, scalar: float):
                torch.ops.aten.fill_(inp, scalar)
                return inp

        inputs = (torch.rand((3, 3, 4, 2), device=self.device), 0.5)
        self.check_model(Model(), inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @common_utils.parametrize("embed_kernel_binary", [False, True])
    def test_repeated_user_defined_triton_kernel(self, embed_kernel_binary):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                for _ in range(3):
                    mul2_inplace_kernel[4,](x, n_elements=4, BLOCK_SIZE=16)
                return x

        inputs = (torch.randn(4, 4, device=self.device),)
        with config.patch({"aot_inductor.embed_kernel_binary": embed_kernel_binary}):
            model = Model()
            self.check_model(model, inputs)
            _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, model, inputs)
            FileCheck().check("launchKernel(").run(code)
            if config.aot_inductor.embed_kernel_binary:
                # Not expect to see launchKernel("CUBIN_FILE_NAME"
                FileCheck().check_not('launchKernel("').run(code)

    @_skip_cpu_triton_backend
    @unittest.skipIf(
        not IS_BIG_GPU, "Skipping triton backend only since not big GPU (not enough SM)"
    )
    def test_convolution(self):
        if self.device == "cpu":
            raise unittest.SkipTest("using triton backend only is not supported on CPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, w, b):
                return torch.ops.aten.convolution(x, w, b, [4], [0], [1], True, [0], 1)

        example_inputs = (
            torch.randn([2, 32, 90], device=self.device),
            torch.randn([32, 16, 8], device=self.device),
            torch.randn([16], device=self.device),
        )
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "Triton",
            }
        ):
            self.check_model(Model(), example_inputs)

    def test_conv_channels_last_input_layout(self):
        # torch.export disables cuDNN while tracing. The conv output layout
        # Inductor plans must still match the channels_last output cuDNN
        # returns at runtime, or batch_norm reads it as NCHW (#208994).
        if self.device != "cuda":
            raise unittest.SkipTest("requires cuDNN")

        class Model(torch.nn.Module):
            def forward(self, x, w, bn_w, bn_b):
                h = torch.nn.functional.conv2d(
                    x.contiguous(memory_format=torch.channels_last), w
                )
                return torch.nn.functional.batch_norm(
                    h, None, None, bn_w, bn_b, training=True
                )

        example_inputs = (
            torch.randn(2, 2, 2, 2, device=self.device),
            torch.randn(2, 2, 1, 1, device=self.device),
            torch.randn(2, device=self.device),
            torch.randn(2, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_zero_size_weight(self):
        class Model(torch.nn.Module):
            def __init__(self, channel, r=8):
                super().__init__()
                self.pool = torch.nn.AdaptiveAvgPool2d(1)
                self.net = torch.nn.Sequential(
                    torch.nn.Linear(channel, channel // r, bias=False),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Linear(channel // r, channel, bias=False),
                    torch.nn.Sigmoid(),
                )

            def forward(self, inp):
                b, c, _, _ = inp.shape
                x = self.pool(inp).view(b, c)
                x = self.net(x).view(b, c, 1, 1)
                x = inp * x
                return x

        inputs = (torch.rand(4, 4, 4, 4, device=self.device),)
        self.check_model(Model(4), inputs)

    def test_zero_size_buffer(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.foo = torch.nn.Buffer(torch.zeros((0, 0), device=device))

            def forward(self, x):
                return x + 1, self.foo

        example_inputs = (torch.rand(4, 4, device=self.device),)
        self.check_model(Model(self.device), example_inputs)

    def test_no_args(self):
        class Model(torch.nn.Module):
            def __init__(self, m, n):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(m, n),
                )
                self.alpha = torch.nn.Parameter(torch.randn(m, n))

            def forward(self):
                return self.weight * self.alpha

        self.check_model(Model(6, 4), ())

    def test_dynamic_scalar(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.criterion_ce = torch.nn.CrossEntropyLoss(reduction="none")

            def forward(self, inputs, targets, split_index=None):
                statistics = {}
                total_loss = self.criterion_ce(inputs, targets).sum()
                statistics["dl"] = total_loss.item()
                return total_loss, statistics

        inputs = (
            torch.rand(4, 4, 4, 4, device=self.device),
            torch.rand(4, 4, 4, 4, device=self.device),
        )
        self.check_model(Model(), inputs)

    def test_symint_item(self):
        class Model(torch.nn.Module):
            def forward(self, tensor):
                return tensor.item()

        inputs = (torch.tensor([1], dtype=torch.int, device=self.device),)
        self.check_model(Model(), inputs)

    def test_symbool_item(self):
        class Model(torch.nn.Module):
            def forward(self, tensor):
                return tensor.item()

        inputs = (torch.tensor([0], dtype=torch.bool, device=self.device),)
        self.check_model(Model(), inputs)

    def test_symfloat_item(self):
        class Model(torch.nn.Module):
            def forward(self, tensor):
                return tensor.item()

        inputs = (torch.tensor([3.14], dtype=torch.float, device=self.device),)
        self.check_model(Model(), inputs)

    def test_constant_original_fqn_and_dtype(self):
        class FooBarModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_parameter("0", torch.nn.Parameter(torch.randn(3, 4)))
                self.test_buf = torch.nn.Buffer(torch.randn(3, 4))
                self.register_parameter(
                    "test_param", torch.nn.Parameter(torch.randn(3, 4))
                )

            def forward(self, x):
                return ((x + self.test_buf) * getattr(self, "0")) / self.test_param

        class TestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.foo_bar = FooBarModule()
                self.register_parameter(
                    "test_param", torch.nn.Parameter(torch.randn(3, 4))
                )
                self.test_buf = torch.nn.Buffer(torch.randn(3, 4))

            def forward(self, x):
                return (self.foo_bar(x) + self.test_param) * self.test_buf

        with torch.no_grad():
            so_path = AOTIRunnerUtil.legacy_compile(
                model=TestModule().to(device=self.device),
                example_inputs=(torch.rand(3, 4, device=self.device),),
            )
        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        expected_original_fqns = {
            "L__self___test_param": "test_param",
            "L__self___test_buf": "test_buf",
            "L__self___foo_bar_0": "foo_bar.0",
            "L__self___foo_bar_test_param": "foo_bar.test_param",
            "L__self___foo_bar_test_buf": "foo_bar.test_buf",
        }
        self.assertEqual(
            expected_original_fqns, runner.get_constant_names_to_original_fqns()
        )

        expected_dtypes = {
            "L__self___test_param": 6,
            "L__self___test_buf": 6,
            "L__self___foo_bar_0": 6,
            "L__self___foo_bar_test_param": 6,
            "L__self___foo_bar_test_buf": 6,
        }
        self.assertEqual(expected_dtypes, runner.get_constant_names_to_dtypes())

    @common_utils.parametrize("runtime_constant_folding", [False, True])
    def test_constants_info_table(self, runtime_constant_folding):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.layers = nn.ModuleList(
                    nn.Linear(8, 8, device=device) for _ in range(8)
                )
                self.w_pre = nn.Buffer(torch.randn(8, 8, device=device))
                self.scale = nn.Buffer(torch.rand(8, device=device).half())
                self.gate = nn.Buffer(torch.rand(8, device=device).bfloat16())
                self.index = nn.Buffer(torch.randperm(8, device=device))
                self.weight_t = nn.Buffer(torch.randn(16, 8, device=device).t())
                self.shift = nn.Buffer(torch.randn(24, device=device)[16:])
                self.bias = nn.Buffer(torch.tensor(0.5, device=device))

            def forward(self, x):
                x = x @ (torch.relu(self.w_pre.t()) + 1)
                for layer in self.layers:
                    x = torch.tanh(layer(x))
                x = x[:, self.index] * self.scale * self.gate + self.shift
                return x @ self.weight_t + self.bias

        model = Model(self.device)
        example_inputs = (torch.randn(4, 8, device=self.device),)
        package_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile,
            model,
            example_inputs,
            inductor_configs={
                "always_keep_tensor_constants": True,
                "aot_inductor.use_runtime_constant_folding": runtime_constant_folding,
            },
        )
        FileCheck().check("static constexpr ConstantEntry constants[] = {").run(code)
        FileCheck().check_not("constants_info_[0].name").run(code)

        compiled = torch._inductor.aoti_load_package(package_path)
        self.assertEqual(compiled(*example_inputs), model(*example_inputs))

        state = model.state_dict()
        fqns = set(compiled.get_constant_fqns())
        folded = {fqn for fqn in fqns if fqn.startswith("_FOLDED_CONST_")}
        self.assertEqual(fqns - folded, set(state))
        self.assertEqual(bool(folded), runtime_constant_folding)

        new_state = {
            fqn: t.flip(0) if fqn == "index" else torch.randn_like(t)
            for fqn, t in state.items()
        }
        compiled.load_constants(new_state, check_full_update=False, user_managed=True)
        model.load_state_dict(new_state)
        self.assertEqual(compiled(*example_inputs), model(*example_inputs))

    def test_masked_select_dynamic(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                mask = x.ge(0.5)
                return torch.masked_select(x, mask)

        example_args = (torch.randn(3, 4, 5, device=self.device),)
        dim0_x_max, dim1_x_max = 100, 7
        dynamic_shapes = {
            "x": {
                0: Dim("dim0_x", max=dim0_x_max),
                1: Dim("dim1_x_max", max=dim1_x_max),
            }
        }
        m = M()
        self.check_model(m, example_args, dynamic_shapes=dynamic_shapes)

    def test_grid_sampler_3d(self):
        class M(torch.nn.Module):
            def forward(self, input, grid):
                return torch.grid_sampler_3d(input, grid, 0, 0, True)

        # input: (N, C, D_in, H_in, W_in), grid: (N, D_out, H_out, W_out, 3)
        example_args = (
            torch.randn(1, 1, 4, 4, 4, device=self.device),
            torch.randn(1, 2, 2, 2, 3, device=self.device),
        )
        self.check_model(M(), example_args)

    def test_proxy_executor_permute(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.permute.default(x, [0, 2, 1])

        example_args = (torch.randn((1, 3001, 201), dtype=torch.complex64),)
        m = M()
        self.check_model(m, example_args)

    def test_proxy_executor_abs(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.abs.default(x)

        example_args = (torch.randn((1, 3001, 201), dtype=torch.complex64),)
        m = M()
        self.check_model(m, example_args)

    def test_proxy_executor_squeeze(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.ops.aten.squeeze.dim(x, 0)

        example_args = (torch.randn((1, 300, 201), dtype=torch.complex64),)
        m = M()
        self.check_model(m, example_args)

    def test_proxy_executor_hann(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self):
                return torch.ops.aten.hann_window.default(400)

        example_args = ()
        m = M()
        self.check_model(m, example_args)

    def test_proxy_executor_scalar_tensor_arg(self):
        # A Python float bound to a Tensor-typed schema arg ("scalar in place of a
        # tensor", a wrapped number) on a no-c-shim op. complex64 forces div.Tensor to
        # fall back to the AOT ProxyExecutor (Inductor has no complex lowering and there
        # is no c-shim), and 2.0 lands in div.Tensor's Tensor-typed `other` slot.
        # Exercises FallbackKernel._materialize_scalar_tensor_args: the scalar is
        # materialized into a constant tensor buffer so the proxy-executor path can
        # serialize it (this previously raised AssertionError: got <class 'float'> in
        # fill_args).
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.div.Tensor(x, 2.0)

        example_args = (torch.randn((1, 300, 201), dtype=torch.complex64),)
        m = M()
        self.check_model(m, example_args)

    def test_proxy_executor_symint_scalar_arg(self):
        # A SymInt (a symbolic scalar from a dynamic shape) bound to a Number/Scalar-typed
        # arg -- arange.default's `end`. Under lite-mode fallback, arange goes through the
        # AOT ProxyExecutor and its symbolic `end` exercises fill_args' NumberType branch
        # (routed via cexpr like the SymIntType branch) plus the host proxy executor's
        # as_sym_int handling. This previously raised: expected arg to be int, float, or
        # bool, got <class 'torch.SymInt'>.
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.arange(x.shape[0], device=x.device, dtype=x.dtype) + x

        # Compile at n=64 and re-run the same artifact at n=257. A second shape is what
        # actually pins the runtime half of the fix: the symbolic `end` has to travel the
        # int64 runtime array (correctly counted by num_ints, read back at the matching
        # index by the host), so a run at a size the artifact was not compiled for must
        # produce arange(257) rather than a stale or misindexed 64.
        dynamic_shapes = ({0: torch.export.Dim("n", min=2, max=4096)},)
        list_example_inputs = [
            (torch.randn(64, device=self.device),),
            (torch.randn(257, device=self.device),),
        ]
        self.check_model_with_multiple_inputs(
            M(),
            list_example_inputs,
            options={"fallback_by_default": True},
            dynamic_shapes=dynamic_shapes,
        )

    def test_proxy_executor_default_scalar_kwarg(self):
        # An op with a defaulted Scalar kwarg (sub.Tensor's `alpha`) routed through the AOT
        # ProxyExecutor under all-fallback. serialize_inputs omits the unprovided default,
        # and the host prefills it statically, so codegen must not count it in the runtime
        # int array -- otherwise num_ints disagrees with the host and the runtime raises
        # "Mismatch between ints consumed and num_ints".
        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.sub.Tensor(x, y)

        example_args = (
            torch.randn(64, device=self.device),
            torch.randn(64, device=self.device),
        )
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_provided_scalar_kwarg(self):
        # The other half of the predicate: the kwarg-only Scalar IS provided, so
        # serialize_inputs emits it and the host registers it as a dynamic int. Codegen
        # must still count it in the runtime int array -- skipping every kwarg-only arg
        # would make the host consume one int too many.
        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.sub.Tensor(x, y, alpha=2)

        example_args = (
            torch.randn(64, device=self.device),
            torch.randn(64, device=self.device),
        )
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_integral_add_scalar(self):
        # The C-shim types alpha as double, so the default alpha=1 would arrive as 1.0,
        # which ATen rejects for integral tensors. Must route to the proxy executor.
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.add.Tensor(x, 1)

        example_args = (torch.randint(0, 10, (64,), device=self.device),)
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_integral_pow_scalar(self):
        # Same rule via an explicit Scalar slot rather than a schema default: through the
        # c-shim the exponent arrives as a double and promotes the int64 base.
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.pow.Tensor_Scalar(x, 2)

        example_args = (
            torch.randint(0, 10, (64,), dtype=torch.int64, device=self.device),
        )
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_bool_scalar_alpha(self):
        # alpha=True arrives as 1.0 through the double ABI, which alpha_check rejects for
        # a Bool result; eager accepts a Boolean alpha. The proxy executor keeps it a bool.
        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.ops.aten.add.Tensor(x, y, alpha=True)

        example_args = (
            torch.tensor([True, False, True, False], device=self.device),
            torch.tensor([True, True, False, False], device=self.device),
        )
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_bool_scalar_infers_dtype(self):
        # full.default infers its dtype from the fill Scalar (True -> bool, 1.0 -> float)
        # and has no tensor arg for the integral-tensor gate to see. dtype is deliberately
        # not passed, so the Scalar drives the output dtype.
        #
        # NB forward-looking guard, not a regression test: full.default's c-shim is
        # version-gated and absent today, so this passes with or without the bool rule.
        # test_proxy_executor_bool_scalar_alpha is the actual regression test.
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.full.default(x.shape, True, device=x.device) & x

        example_args = (torch.tensor([True, False, True], device=self.device),)
        self.check_model(M(), example_args, options={"fallback_by_default": True})

    def test_proxy_executor_empty_int_list_arg(self):
        # An EMPTY (Sym)IntList argument on an op dispatched through the AOT
        # ProxyExecutor -- e.g. the size/stride of a 0-d aten.empty_strided([], []).
        # An empty list contributes no runtime ints, so the host's dynamic-arg loop
        # skipped the slot entirely and the argument reached the op as None, where
        # toIntList() aborts with "Expected SymIntList or IntList but got None".
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::sum_to_shape",
                "(Tensor a, SymInt[] shape) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl(
                "mylib::sum_to_shape", "CompositeExplicitAutograd", lib=lib
            )
            @torch.library.register_fake("mylib::sum_to_shape", lib=lib)
            def sum_to_shape_impl(a: torch.Tensor, shape: list[int]) -> torch.Tensor:
                return a.sum().expand(shape).clone()

            class M(torch.nn.Module):
                def forward(self, x):
                    # An empty shape: reduce all the way down to a 0-d tensor.
                    return torch.ops.mylib.sum_to_shape(x, []) + 1

            example_args = (torch.randn(8, device=self.device),)
            self.check_model(M(), example_args, options={"fallback_by_default": True})

    @parametrize("empty_middle", [False, True])
    @config.patch({"triton.autotune_at_compile_time": False, "memory_planning": True})
    def test_nested_tensor_list_fallback(self, empty_middle):
        with torch.library._scoped_library("nested_fallback", "FRAGMENT") as lib:
            torch.library.define(
                "nested_fallback::lists",
                "(Tensor x) -> (Tensor[], Tensor[], Tensor[])",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl(
                "nested_fallback::lists", "CompositeExplicitAutograd", lib=lib
            )
            @torch.library.register_fake("nested_fallback::lists", lib=lib)
            def lists(x):
                return [x + 1, x * 2], [] if empty_middle else [x - 3], [x.square()]

            class Model(torch.nn.Module):
                def forward(self, x):
                    first, middle, last = torch.ops.nested_fallback.lists(x.sin())
                    result = first[0] * first[1] + last[0]
                    if not empty_middle:
                        result = result + middle[0]
                    return result

            inputs = [
                (torch.randn(batch, 16, device=self.device),) for batch in (4, 7, 12)
            ]
            self.check_model_with_multiple_inputs(
                Model(),
                inputs,
                dynamic_shapes=({0: Dim("batch", min=2, max=32)},),
            )

    @config.patch({"triton.autotune_at_compile_time": False})
    def test_mutating_empty_tensor_list_fallback(self):
        from torch._inductor.lowering import (
            fallbacks,
            lowerings,
            make_fallback,
            needs_realized_inputs,
        )

        with torch.library._scoped_library("empty_list_fallback", "FRAGMENT") as lib:
            lib.define("fill(Tensor x) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
            lib.define(
                "empty_out(Tensor(a!) out) -> Tensor[]",
                tags=torch.Tag.pt2_compliant_tag,
            )
            lib.impl(
                "fill", lambda x: torch.full_like(x, 7), "CompositeExplicitAutograd"
            )
            lib.impl("fill", lambda x: torch.empty_like(x), "Meta")

            def empty_out(out):
                out.fill_(7)
                return []

            lib.impl("empty_out", empty_out, "CompositeExplicitAutograd")
            lib.impl("empty_out", lambda out: [], "Meta")
            empty = torch.ops.empty_list_fallback.empty_out.default
            functional = torch.ops.empty_list_fallback.fill.default

            def unreachable_functionalize(out):
                raise AssertionError("empty_out is introduced after functionalization")

            # FallbackKernel requires a Functionalize kernel for mutable
            # Tensor[]-returning ops; the post-grad rewrite never runs it.
            lib.impl("empty_out", unreachable_functionalize, "Functionalize")
            self.addCleanup(lowerings.pop, empty, None)
            self.addCleanup(needs_realized_inputs.discard, empty)
            self.addCleanup(fallbacks.discard, empty)
            make_fallback(empty, warn=False)

            class Model(torch.nn.Module):
                def forward(self, x):
                    y = torch.ops.empty_list_fallback.fill(x.sin())
                    return y * x.cos()

            def mutate_after_functionalize(graph):
                nodes = graph.find_nodes(op="call_function", target=functional)
                self.assertEqual(len(nodes), 1)
                node = nodes[0]
                node.replace_all_uses_with(node.args[0])
                node.target = empty
                node.meta["val"] = []
                graph.lint()

            with config.patch(post_grad_custom_post_pass=mutate_after_functionalize):
                self.check_model(Model(), (torch.randn(4, 8, device=self.device),))

    def test_proxy_executor_error_message_preserved(self):
        @torch.library.custom_op("aoti_test::validate_input", mutates_args=())
        def validate_input(x: torch.Tensor) -> torch.Tensor:
            if x.isnan().any():
                raise RuntimeError("NaN detected in input tensor")
            return x.clone()

        @validate_input.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        from torch._inductor.lowering import make_fallback

        make_fallback(torch.ops.aoti_test.validate_input.default, warn=False)

        class M(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = torch.ops.aoti_test.validate_input(x)
                return x * 2

        m = M()
        sample = torch.ones(3, device=self.device)
        so_path = AOTIRunnerUtil.compile(m, (sample,))
        aoti_module = torch._inductor.aoti_load_package(so_path)
        result = aoti_module(sample)
        self.assertTrue(torch.allclose(result, sample * 2))
        nan_input = torch.tensor([1.0, float("nan"), 3.0], device=self.device)
        with self.assertRaisesRegex(RuntimeError, "NaN detected in input tensor"):
            aoti_module(nan_input)
        result2 = aoti_module(sample)
        self.assertTrue(torch.allclose(result2, sample * 2))

    @skip_if_device(
        lambda device: device == "mps", "bfloat16 custom op fallback not covered on MPS"
    )
    @unittest.skipIf(IS_FBCODE, "Not yet runnable in fbcode")
    @config.patch({"size_asserts": True, "fx_graph_cache": False})
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_aoti_custom_op_bad_fake_dtype_fails_fast(self):
        if self.device == "mps":
            raise unittest.SkipTest("bfloat16 custom op fallback not covered on MPS")

        namespace = f"aoti_test_bad_fake_dtype_{uuid.uuid4().hex}"

        @torch.library.custom_op(f"{namespace}::bad_meta_mul", mutates_args=())
        def bad_meta_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a * b

        @bad_meta_mul.register_fake
        def _(a, b):
            return torch.empty_like(a, dtype=torch.bfloat16)

        from torch._inductor.lowering import make_fallback

        op = getattr(torch.ops, namespace).bad_meta_mul
        make_fallback(op.default, warn=False)

        class M(torch.nn.Module):
            def forward(self, a, b):
                x = op(a, b)
                return x + 1

        sample = (
            torch.randn(16, device=self.device, dtype=torch.float32),
            torch.randn(16, device=self.device, dtype=torch.float32),
        )
        package_path, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, M(), sample)
        FileCheck().check("aoti_torch_proxy_executor_call_function").check(
            "if (_check_aoti_runtime_check_inputs_env()) { assert_size_stride("
        ).check('"torch.bfloat16"').run(code)

        aoti_module = torch._inductor.aoti_load_package(package_path)
        with self.assertRaisesRegex(
            RuntimeError,
            r"(?s)expected dtype torch\.bfloat16 but got dtype code .*incorrect fake",
        ):
            aoti_module(*sample)

    @unittest.skipIf(IS_FBCODE, "Not yet runnable in fbcode")
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_check_error_message_preserved(self):
        # Exception thrown from CONVERT_EXCEPTION_TO_ERROR_CODE at the outer
        # AOTI C ABI boundary (i.e. not from an aoti_torch_* shim) must reach
        # Python via AOTInductorGetLastError, not be flattened to the generic
        # "run_func_(...) API call failed" message.
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        m = M()
        good = torch.randn(4, dtype=torch.float32, device=self.device)
        bad_dtype = good.to(torch.float16)
        so_path = AOTIRunnerUtil.compile(m, (good,))
        aoti_module = torch._inductor.aoti_load_package(so_path)
        aoti_module(good)
        with self.assertRaisesRegex(RuntimeError, "unmatched dtype"):
            aoti_module(bad_dtype)

    def test_fqn(self):
        class NestedChild(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.nestedchild3buffer = torch.nn.Buffer(torch.ones(2, 3) * 3)

            def forward(self, x):
                return x / self.nestedchild3buffer

        class Child1(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.nested = NestedChild()
                self.register_parameter(
                    "child1param", torch.nn.Parameter(torch.ones(2, 3))
                )

            def forward(self, x):
                x = self.nested(x)
                return x + self.child1param

        class Child2(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.child2buffer = torch.nn.Buffer(torch.ones(2, 3) * 2)

            def forward(self, x):
                return x - self.child2buffer

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.foo = Child1()
                self.bar = Child2()
                self.register_parameter(
                    "rootparam", torch.nn.Parameter(torch.ones(2, 3) * 4)
                )

            def forward(self, x):
                x = x * self.rootparam
                x = self.foo(x)
                x = self.bar(x)
                return x

        self.check_model(MyModule(), (torch.randn(2, 3, device=self.device),))

    def test_model_modified_weights(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M = 16
        N = 10
        K = 128
        example_inputs = (torch.randn(2, M, K, device=self.device),)
        model = Model(N, K, self.device)
        self.check_model(model, example_inputs)

        # Update model weights, after this AOTInductor should re-generate model.so
        # if weights are stored in the model.so
        model.weight += 1
        self.check_model(model, example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @skipIfWindowsXPU(msg="crash on Windows XPU.")
    def test_triton_kernel_extern_kernel_arg(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.zeros_like(x)
                # torch.mm is ExternKernelOut
                add_kernel[(4,)](x, torch.mm(x, y), out, 4, 16)
                return out

        example_inputs = (
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        )

        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_triton_kernel_multi_output_arg(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.zeros_like(x)
                # torch.sort creates fallback kernel and hence MultiOutput
                add_kernel[(4,)](x, torch.sort(y).values, out, 4, 16)
                return out

        example_inputs = (
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(4, 4, device=GPU_TYPE),
        )

        self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    def test_triton_kernel_reinterpret_view_mem_leak(self):
        # Check for memory leak when using user-defined Triton Kernel + AOTI.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                out = torch.zeros_like(x)
                yy = y * y
                # reshape creates a ReinterpretView
                add_kernel[(4,)](x, yy.reshape_as(x), out, 4, 16)
                return out

        example_inputs = (
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(1, 16, device=GPU_TYPE),
        )

        package_path: str = AOTIRunnerUtil.compile(
            Model(),
            example_inputs,
        )
        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        # Don't assign outputs to a variable b/c it will allocate GPU memory.
        device_interface = get_interface_for_device(GPU_TYPE)
        device: int = device_interface.current_device()
        mem_before = device_interface.memory_allocated(device)
        aot_inductor_module(*example_inputs)
        aot_inductor_module(*example_inputs)
        mem_after = device_interface.memory_allocated(device)
        self.assertEqual(mem_before, mem_after)

        actual = aot_inductor_module(*example_inputs)
        expected = Model()(*example_inputs)
        torch.testing.assert_close(actual, expected)

    @_requires_non_mps_gpu
    @torch._dynamo.config.patch(capture_scalar_outputs=True)
    @common_utils.parametrize("dynamic", [False, True])
    @common_utils.parametrize("autotuning", [False, True])
    def test_triton_kernel_unbacked_symint_in_grid(self, dynamic, autotuning):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y, n_elements_tensor):
                output = torch.zeros_like(x)
                n_elements_symint = n_elements_tensor.item()
                n_elements = x.numel()

                def grid(meta):
                    return (triton.cdiv(n_elements_symint, meta["BLOCK_SIZE"]),)

                if autotuning:
                    add_kernel_autotuned[grid](
                        x,
                        y,
                        output,
                        n_elements,
                    )
                else:
                    add_kernel[grid](
                        x,
                        y,
                        output,
                        n_elements,
                        BLOCK_SIZE=16,
                    )

                return output

        example_inputs = (
            torch.randn(123, device=GPU_TYPE),
            torch.randn(123, device=GPU_TYPE),
            torch.tensor(123),
        )

        dynamic_shapes = None
        if dynamic:
            dim0 = Dim("s0", min=2, max=1024)
            dynamic_shapes = {
                "x": {0: dim0},
                "y": {0: dim0},
                "n_elements_tensor": {},
            }

        self.check_model(
            Model(),
            example_inputs,
            dynamic_shapes=dynamic_shapes,
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(
        not PLATFORM_SUPPORTS_MEM_EFF_ATTENTION, "Some archs don't support mem eff SDPA"
    )
    def test_scaled_dot_product_efficient_attention(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, q, k, v, attn_bias):
                return torch.ops.aten._scaled_dot_product_efficient_attention(
                    q, k, v, attn_bias, False
                )[0]

        example_inputs = (
            torch.randn(4, 4, 36, 36, device=GPU_TYPE),
            torch.randn(4, 4, 36, 36, device=GPU_TYPE),
            torch.randn(4, 4, 36, 36, device=GPU_TYPE),
            torch.randn(4, 4, 36, 36, device=GPU_TYPE),
        )
        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(not SM90OrLater, "FA3 requires SM90+")
    def test_varlen_attn_paged_kv_cache(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        from torch.nn.attention.varlen import varlen_attn

        batch_size, num_heads, head_dim = 2, 4, 64
        page_size, max_pages_per_seq = 64, 2
        cache_seqlen, new_seqlen = 32, 1

        class Model(torch.nn.Module):
            def forward(self, q, k_pages, v_pages, cu_seq_q, seqused_k, page_table):
                return varlen_attn(
                    query=q,
                    key=k_pages,
                    value=v_pages,
                    cu_seq_q=cu_seq_q,
                    cu_seq_k=None,
                    max_q=new_seqlen,
                    max_k=max_pages_per_seq * page_size,
                    seqused_k=seqused_k,
                    page_table=page_table,
                )

        total_new = new_seqlen * batch_size
        total_pages = batch_size * max_pages_per_seq
        example_inputs = (
            torch.randn(
                total_new, num_heads, head_dim, dtype=torch.bfloat16, device=self.device
            ),
            torch.randn(
                total_pages,
                page_size,
                num_heads,
                head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            ),
            torch.randn(
                total_pages,
                page_size,
                num_heads,
                head_dim,
                dtype=torch.bfloat16,
                device=self.device,
            ),
            torch.arange(
                0, total_new + 1, new_seqlen, dtype=torch.int32, device=self.device
            ),
            torch.full(
                (batch_size,), cache_seqlen, dtype=torch.int32, device=self.device
            ),
            torch.arange(total_pages, dtype=torch.int32, device=self.device).reshape(
                batch_size, max_pages_per_seq
            ),
        )

        with use_fa3():
            self.check_model(Model(), example_inputs)

    def test_aoti_runtime_asserts(self):
        from torch.export._draft_export import draft_export, FailureType

        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo",
                "(Tensor a, Tensor b) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo", "cpu", lib=lib)
            def foo(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return a[: b.item()]

            @torch.library.register_fake("mylib::foo", lib=lib)
            def foo_fake_impl(a, b):
                ctx = torch.library.get_ctx()
                u = ctx.new_dynamic_size()
                return torch.empty(u)

            class M(torch.nn.Module):
                def forward(self, a, b):
                    res = torch.ops.mylib.foo(a, b)
                    s = res.shape[0]
                    torch._check(s > 3)
                    torch._check(s < a.shape[0])
                    return a[s - 3]

            example_inputs = (torch.randn(100), torch.tensor(10))
            ep = draft_export(M(), example_inputs)
            report = ep._report
            need_config_patch = any(
                not f.xfail and f.failure_type == FailureType.MISMATCHED_FAKE_KERNEL
                for f in report.failures
            )
            m = ep.module()

            # This should no longer be needed after #150093
            from torch._functorch import config as functorch_config

            with functorch_config.patch(
                {"generate_fake_kernels_from_real_mismatches": need_config_patch}
            ):
                pt2_file = torch._inductor.aoti_compile_and_package(ep)
            optimized = torch._inductor.aoti_load_package(pt2_file)

            self.assertTrue(same(optimized(*example_inputs), m(*example_inputs)))

            with self.assertRaisesRegex(Exception, "Expected .* but received"):
                optimized(torch.randn(100), torch.tensor(2))

    @patch.dict(os.environ, {"TORCHINDUCTOR_SCALAR_ASSERTS_FULL": "1"})
    def test_aoti_runtime_asserts_backed_symint(self):
        if not full_aoti_runtime_assert():
            raise unittest.SkipTest("full runtime assert not turned on")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x.reshape(100, -1).clone()
                y = y + 1
                return y

        model = Model().to(self.device)
        input1 = (torch.rand(100, device=self.device),)
        input2 = (torch.rand(2099, device=self.device),)
        dynamic_shapes = {
            "x": {0: torch.export.Dim.DYNAMIC},
        }
        package_path = AOTIRunnerUtil.compile(
            model,
            input1,
            dynamic_shapes=dynamic_shapes,
        )
        optimized = torch._inductor.aoti_load_package(package_path)
        self.assertEqual(model(*input1), optimized(*input1))
        with self.assertRaisesRegex(Exception, "Expected .* but received"):
            optimized(*input2)

    @skipIfMsvcCl("TODO: (xuhancn) confirm, Crash: access violation")
    def test_index_put_with_none_index(self):
        # index_put falls back in the deterministic mode
        with DeterministicGuard(True):

            class Model(torch.nn.Module):
                def forward(self, x, i1, i2, y):
                    return torch.ops.aten.index_put(
                        x,
                        (None, None, i1, i2.transpose(0, 1)),
                        y,
                        accumulate=True,
                    )

            example_inputs = (
                torch.rand(8, 192, 30, 30, device=self.device),
                torch.zeros(3, 14, 1, 1, dtype=torch.int64, device=self.device),
                torch.ones(14, 3, dtype=torch.int64, device=self.device),
                torch.randn(8, 192, 3, 14, 3, 14, device=self.device),
            )
            self.check_model(Model(), example_inputs)

    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_checks(self):
        class Model(torch.nn.Module):
            def forward(self, inputs):
                return list(inputs.values())

        inputs = {}
        dtypes = [
            torch.float16,
            torch.float32,
            torch.bool,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ]

        if not TEST_MPS:
            dtypes.append(torch.float64)
        if PLATFORM_SUPPORTS_BF16 and not TEST_XPU:
            dtypes.append(torch.bfloat16)

        for dtype in dtypes:
            inputs[f"x_{str(dtype)}"] = torch.ones(
                4, 8, 10, dtype=dtype, device=self.device
            )

        dim0 = Dim("s0", min=2, max=1024)
        dim1 = Dim("s1", min=2, max=512)
        dim2 = Dim("s2", min=2, max=128)
        dynamic_shapes = {
            "x_torch.float16": {0: dim0},
            "x_torch.float32": {0: dim0},
            "x_torch.bool": {1: dim1},
            "x_torch.int8": {1: dim1},
            "x_torch.int16": {},
            "x_torch.int32": {2: dim2},
            "x_torch.int64": {2: dim2},
            "x_torch.uint8": {2: dim2},
        }
        if not TEST_MPS:
            dynamic_shapes["x_torch.float64"] = {0: dim0}
        if PLATFORM_SUPPORTS_BF16 and not TEST_XPU:
            dynamic_shapes["x_torch.bfloat16"] = {1: dim1}

        m = Model()
        inputs = (inputs,)
        dynamic_shapes = (dynamic_shapes,)
        with torch.no_grad():
            so_path = AOTIRunnerUtil.legacy_compile(
                m, inputs, dynamic_shapes=dynamic_shapes
            )

        # Expected results for the following checks:
        # ("unmatched dtype", "unmatched dim value at", "dim value is too", "unmatched stride value at")
        if PLATFORM_SUPPORTS_BF16 and not TEST_XPU:
            # 10 dynamic dims
            expected_results = (10, 21, 18, 21)
        elif TEST_MPS:
            # 8 dynamic dims
            expected_results = (8, 17, 14, 16)
        else:
            # 9 dynamic dims
            expected_results = (9, 19, 16, 19)

        with open(os.path.splitext(so_path)[0] + ".cpp") as cpp:
            src_code = cpp.read()
            FileCheck().check_count(
                "unmatched dtype",
                expected_results[0],
                exactly=True,
            ).run(src_code)
            FileCheck().check_count(
                "unmatched dim value at",
                expected_results[1],
                exactly=True,
            ).run(src_code)
            FileCheck().check_count(
                "dim value is too",
                expected_results[2],
                exactly=True,
            ).run(src_code)
            FileCheck().check_count(
                "unmatched stride value at",
                expected_results[3],
                exactly=True,
            ).run(src_code)

        self.check_model(m, inputs)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_assert_size_stride_guarded_by_env_check(self):
        # Verify that assert_size_stride calls in AOTI-generated code are
        # guarded by _check_aoti_runtime_check_inputs_env() so they only
        # fire when AOTI_RUNTIME_CHECK_INPUTS is set.
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.linalg.qr(x)[0]

        example_inputs = (torch.randn(4, 4, device=self.device),)
        _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, Model(), example_inputs)
        FileCheck().check(
            "if (_check_aoti_runtime_check_inputs_env()) { assert_size_stride("
        ).run(code)

    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_checks_fp8(self):
        # cuda/xpu only
        if self.device not in ["cuda", "xpu"]:
            return

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x0, x1):
                t = x0.to(torch.float) + x1.to(torch.float)
                return t

        inputs = []
        for dtype in (
            e4m3_type,  # float8_e4m3fn (CUDA) or float8_e4m3fnuz (ROCm)
            e5m2_type,  # float8_e5m2 (CUDA) or float8_e5m2fnuz (ROCm)
        ):
            inputs.append(torch.ones(8, 8, 8, dtype=dtype, device=self.device))
        dim0 = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "x0": {0: dim0},
            "x1": {0: dim0},
        }
        with torch.no_grad():
            self.check_model(
                Model(),
                tuple(inputs),
                dynamic_shapes=dynamic_shapes,
            )

    @skipIfXpu(msg="Total size of kernel arguments exceeds driver limit on XPU")
    def test_runtime_checks_large(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, *inputs):
                # Export preserves unused user inputs and generates runtime checks for them.
                return inputs[0]

        num_inputs = 100 if self.use_minimal_arrayref_interface else 1000
        inputs = []
        for _ in range(num_inputs):
            inputs.append(torch.ones(8, 8, 8, dtype=torch.float16, device=self.device))
        inputs = tuple(inputs)
        model = Model()
        with torch.no_grad():
            # This test calls compile directly rather than self.check_model, so
            # propagate the copied test class' ArrayRef settings explicitly.
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile,
                model,
                inputs,
                inductor_configs={
                    "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                    "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
                },
            )
        FileCheck().check(f"check_input_{num_inputs - 1}(input_handles);").run(code)

    def test_runtime_checks_complex(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x0, x1, x2):
                return (x0, x1, x2)

        inputs = []
        x0 = torch.tensor([1, -1], dtype=torch.complex32, device=self.device)
        x1 = torch.tensor(
            [1 + 1j, -1 + 1j, -2 + 2j, 3 - 3j, 0, 1j, 1, -1],
            dtype=torch.complex64,
            device=self.device,
        )
        x2 = torch.tensor(
            128,
            dtype=highest_precision_complex(self.device),
            device=self.device,
        )
        inputs.append(x0)
        inputs.append(x1)
        inputs.append(x2)
        dim0 = Dim("s0", min=2, max=1024)
        dynamic_shapes = {
            "x0": {0: dim0},
            "x1": {},
            "x2": {},
        }
        with torch.no_grad():
            self.check_model(
                Model(),
                tuple(inputs),
                dynamic_shapes=dynamic_shapes,
            )

    @unittest.skipIf(IS_FBCODE, "Not yet runnable in fbcode")
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_checks_dtype_failed(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                y = x.type(torch.float)
                return y

        x = torch.randn(1, 4, dtype=torch.float16, device=self.device)
        model = Model()
        with torch.no_grad():
            package_path: str = AOTIRunnerUtil.compile(
                model,
                (x,),
            )
        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        x_casted = x.float()
        with self.assertRaisesRegex(Exception, ""):
            aot_inductor_module(x_casted)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_checks_device_type_failed(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return x + 1

        x = torch.randn(1, 4, dtype=torch.float16, device="cpu")
        model = Model()
        with torch.no_grad():
            package_path: str = AOTIRunnerUtil.compile(
                model,
                (x,),
            )

        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        aot_inductor_module(x)
        x_casted = x.to(GPU_TYPE)
        with self.assertRaisesRegex(Exception, ""):
            aot_inductor_module(x_casted)

    def test_non_contiguous_output_alias(self):
        # Test return x, x.contiguous() where x is non-contiguous.
        class Model(torch.nn.Module):
            def forward(self, x):
                squared = x * x
                transposed = squared.t()  # non-contiguous
                contig = transposed.contiguous()
                return transposed, contig

        x = torch.randn(3, 4, dtype=torch.float16, device=self.device)
        model = Model()
        with torch.no_grad():
            result = AOTIRunnerUtil.run(
                model,
                (x,),
            )
        actual = model(x)
        self.assertTrue(same(result, actual))

        # contiguous() should create a new tensor
        self.assertTrue(result[0].data_ptr() != result[1].data_ptr())

    def test_multiple_output_alias(self):
        # Test when multiple outputs alias the same tensor
        class Model(torch.nn.Module):
            def forward(self, x):
                squared = x * x
                contig = squared.contiguous()  # alias
                reshaped = squared.reshape(squared.shape)  # alias
                cubed = squared * x
                return squared, contig, reshaped, cubed

        x = torch.randn(3, 4, dtype=torch.float32, device=self.device)
        model = Model()

        with torch.no_grad():
            result = AOTIRunnerUtil.run(
                model,
                (x,),
            )
        actual = model(x)
        self.assertTrue(same(result, actual))

        # squared, contig and reshaped alias the same tensor.
        self.assertTrue(result[0].data_ptr() == result[1].data_ptr())
        self.assertTrue(result[0].data_ptr() == result[2].data_ptr())
        # cubed shouldn't be an alias.
        self.assertTrue(result[0].data_ptr() != result[3].data_ptr())

    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_checks_shape_failed(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return x

        x = torch.randn(4, 4, 4, dtype=torch.float16, device=self.device)
        y0 = torch.randn(8, 4, 4, dtype=torch.float16, device=self.device)
        y1 = torch.randn(4, 8, 4, dtype=torch.float16, device=self.device)
        y2 = rand_strided(
            (4, 4, 4), (16, 1, 4), dtype=torch.float16, device=self.device
        )
        # batch size is outside of the range
        y3 = torch.randn(2048, 3, 4, dtype=torch.float16, device=self.device)
        y4 = torch.randn(2048, 4, 4, dtype=torch.float16, device=self.device)
        dim0 = Dim("s0", min=4, max=1024)
        dynamic_shapes = {
            "x": {0: dim0},
        }
        model = Model()
        with torch.no_grad():
            package_path: str = AOTIRunnerUtil.compile(
                model, (x,), dynamic_shapes=dynamic_shapes
            )
        aot_inductor_module = torch._inductor.aoti_load_package(
            package_path, num_runners=1
        )
        # dynamic dim works fine
        _ = aot_inductor_module(y0)
        with self.assertRaisesRegex(Exception, "unmatched dim value at 1"):
            aot_inductor_module(y1)
        with self.assertRaisesRegex(Exception, "unmatched stride value at 1"):
            aot_inductor_module(y2)
        with self.assertRaisesRegex(Exception, "dim value is too large at 0"):
            aot_inductor_module(y3)
        with self.assertRaisesRegex(Exception, "dim value is too large at 0"):
            aot_inductor_module(y4)
        # The package runs one model instance, so each rejected call must have
        # returned it to the pool for this call to run.
        self.assertEqual(aot_inductor_module(y0), y0)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps",
        "requires GPU with memory_allocated support",
    )
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_runtime_check_overbound_no_input_leak(self):
        # When AOTI_RUNTIME_CHECK_INPUTS rejects an over-bound input, the check
        # throws before the input handles are stolen into RAII. A correct runner
        # must free those un-stolen handles; otherwise every rejected call leaks
        # one at::Tensor (and its backing GPU storage) per input.
        # MPS has no memory_allocated accounting (needed below); skip CPU and MPS.
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU with memory_allocated support")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2048, 2048)

            def forward(self, x):
                return self.linear(x)

        model = Model().to(self.device)
        x = torch.randn(8, 2048, device=self.device)  # example within bound
        dim0 = Dim("b", min=1, max=64)  # compiled upper bound = 64
        with torch.no_grad():
            package_path: str = AOTIRunnerUtil.compile(
                model, (x,), dynamic_shapes={"x": {0: dim0}}
            )
        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        # in-bound call works and warms up the allocator
        aot_inductor_module(torch.randn(8, 2048, device=self.device))

        device_interface = get_interface_for_device(GPU_TYPE)
        device = device_interface.current_device()
        device_interface.synchronize()
        mem_before = device_interface.memory_allocated(device)
        # Repeatedly reject FRESH over-bound inputs; storage must not be retained.
        for _ in range(64):
            over = torch.randn(128, 2048, device=self.device)  # 128 > 64 -> rejected
            with self.assertRaisesRegex(Exception, "dim value is too large"):
                aot_inductor_module(over)
            del over
        device_interface.synchronize()
        mem_after = device_interface.memory_allocated(device)
        self.assertEqual(mem_after, mem_before)

    def test_add_complex(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        x = torch.tensor(
            [1 + 1j, -1 + 1j, -2 + 2j, 3 - 3j, 0, 1j, 1, -1], device=self.device
        )
        y = torch.tensor(
            [1 + 1j, -1 + 1j, -2 + 2j, 3 - 3j, 0, 1j, 1, -1], device=self.device
        )
        self.check_model(Model(), (x, y))

    def test_embedding_bag(self):
        class Model(torch.nn.Module):
            def forward(self, w, i, o):
                return torch.ops.aten._embedding_bag(w, i, o, False, 0, False, None)

        example_inputs = (
            torch.randn([10, 4], device=self.device),
            torch.randint(10, [8], device=self.device),
            torch.tensor([0, 2, 6], device=self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_fft_c2c(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.fft.fftn(x), torch.fft.fftn(x).real

        example_inputs = (torch.randn(16, 16, 16, device=self.device),)
        self.check_model(Model(), example_inputs)

    def test_bool_input(self):
        # Specialize on whichever branch the example input for b is
        class Model(torch.nn.Module):
            def forward(self, x, b):
                if b:
                    return x * x
                else:
                    return x + x

        example_inputs = (torch.randn(3, 3, device=self.device), True)
        self.check_model(Model(), example_inputs)

    def test_int_list_input(self):
        class Model(torch.nn.Module):
            def forward(self, x, i):
                return x * i[0] * i[1]

        example_inputs = (torch.randn(3, 3, device=self.device), [3, 4])
        self.check_model(Model(), example_inputs)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_nested_tensor_from_jagged(self):
        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = nn.Sequential(
                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.Sigmoid()
                )

            def forward(self, values, offsets):
                nt = torch.nested.nested_tensor_from_jagged(values, offsets)
                res = self.mlp(nt)
                return res.values()

        model = Model().to(device=self.device)

        example_inputs_1 = (
            torch.randn((15, 128), device=self.device),
            torch.tensor([0, 3, 4, 10, 15], device=self.device),
        )

        # same "NT batch size", different actual amount of data
        example_inputs_2 = (
            torch.randn((31, 128), device=self.device),
            torch.tensor([0, 1, 20, 25, 31], device=self.device),
        )

        # same actual amount of data, different "NT batch size"
        example_inputs_3 = (
            torch.randn((15, 128), device=self.device),
            torch.tensor([0, 3, 10, 15], device=self.device),
        )

        # different "NT batch size"
        example_inputs_4 = (
            torch.randn((37, 128), device=self.device),
            torch.tensor([0, 5, 16, 25, 29, 37], device=self.device),
        )

        dim0_values = Dim("dim0_values", min=1, max=128)
        dim0_offsets = Dim("dim0_offsets", min=1, max=9)
        dynamic_shapes = {"values": {0: dim0_values}, "offsets": {0: dim0_offsets}}
        example_inputs_list = [
            example_inputs_1,
            example_inputs_2,
            example_inputs_3,
            example_inputs_4,
        ]
        for example_input in example_inputs_list:
            actual = AOTIRunnerUtil.legacy_run(
                self.device,
                model,
                example_input,
                dynamic_shapes=dynamic_shapes,
            )
            self.assertTrue(same(model(*example_input), actual))

    @common_utils.decorateIf(
        skip_if_device(
            lambda device: device == "cpu" and IS_MACOS,
            "max_autotune not supported on macos",
        ),
        lambda p: p["max_autotune"],
    )
    @common_utils.parametrize("max_autotune", [True, False])
    def test_misc_1(self, max_autotune):
        if self.device == "cpu" and IS_MACOS and max_autotune:
            raise unittest.SkipTest("max_autotune not supported on macos")

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = nn.Sequential(
                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.Sigmoid()
                )
                self.emb = nn.EmbeddingBag(num_embeddings=128, embedding_dim=32)
                self.over_arch = nn.Sequential(
                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 32), nn.Sigmoid()
                )

            def forward(self, x, y):
                mlp_output = self.mlp(x)
                emb_output = self.emb(y)
                return self.over_arch(torch.concat([mlp_output, emb_output], dim=1))

        example_inputs = (
            torch.randn(16, 128, device=self.device),
            torch.randint(0, 128, (16, 10), device=self.device),
        )
        self.check_model(
            Model(), example_inputs, options=dict(max_autotune=max_autotune)
        )

    @skip_if_no_torchvision
    def test_torchvision_transforms_functional_tensor_resize(self):
        import torchvision

        # https://fb.workplace.com/groups/1075192433118967/permalink/1501860707118802/
        class A(torch.nn.Module):
            def forward(self, image: torch.Tensor, target_size: torch.Tensor):
                target_h, target_w = target_size.tolist()
                torch._check(target_h > 0)
                torch._check(target_w > 0)
                torch._check(target_h <= 4000)
                torch._check(target_w <= 4000)

                return torchvision.transforms._functional_tensor.resize(
                    image,
                    size=[target_h, target_w],
                    interpolation="bilinear",
                    antialias=False,
                )

        model = A()
        example_inputs = (
            torch.ones([3, 800, 600], device=self.device),
            torch.tensor([448, 336], device=self.device),
        )
        dynamic_shapes = {
            "image": {
                1: torch.export.Dim("height", min=1, max=4000),
                2: torch.export.Dim("width", min=1, max=4000),
            },
            "target_size": None,
        }
        self.check_model(model, example_inputs, dynamic_shapes=dynamic_shapes)

    @unittest.skipIf(config.triton.native_matmul, "matmul is generated")
    def test_aoti_debug_printer_codegen(self):
        # basic addmm model to test codegen for aoti intermediate debug printer
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M = 8
        N = 6
        K = 16
        model = Model(N, K, self.device)
        batch = 2
        a = torch.randn(batch, M, K, device=self.device)
        example_inputs = (a,)

        if self.device == "mps":
            kernel_calls = [("aoti_torch_mps_addmm_out", 2)]
        elif self.device == GPU_TYPE:
            kernel_calls = [
                ("triton_poi_fused_0", 1),
                (f"aoti_torch_{GPU_TYPE}_addmm_out", 2),
            ]
        else:
            kernel_calls = [("aoti_torch_cpu_addmm_out", 2)]

        # test default debug printing all tensor values codegen
        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )

            # check the c shim print_tensor_handle call is triggered by the config and injected the cpp output code as expected
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)

            # check the codegen for debug printing around the actual kernel call is expected

            for kernel_call, count in kernel_calls:
                FileCheck().check_count(
                    f"before_launch - {kernel_call}",
                    count,
                ).run(code)
                FileCheck().check_count(
                    f"after_launch - {kernel_call}",
                    count,
                ).run(code)

        # test printing selected kernel's tensor values codegen
        filtered_kernel_name = f"aoti_torch_{self.device}_addmm_out"
        with config.patch(
            {
                "aot_inductor.debug_intermediate_value_printer": "2",
                "aot_inductor.filtered_kernel_names": filtered_kernel_name,
            }
        ):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
            filtered_kernel_calls = [
                (filtered_kernel_name, 2),
            ]
            for kernel_call, count in filtered_kernel_calls:
                FileCheck().check_count(
                    f"before_launch - {kernel_call}",
                    count,
                ).run(code)
                FileCheck().check_count(
                    f"after_launch - {kernel_call}",
                    count,
                ).run(code)

            kernel_calls_not_to_print = [
                kernel_call
                for kernel_call in kernel_calls
                if kernel_call[0] != filtered_kernel_name
            ]
            for kernel_name, _ in kernel_calls_not_to_print:
                FileCheck().check_not(f"before_launch - {kernel_name}").run(code)
                FileCheck().check_not(f"after_launch - {kernel_name}").run(code)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    @unittest.skipIf(
        config.triton.native_matmul, "different kernel name when native matmul"
    )
    @common_utils.parametrize("enable_kernel_profile", (True, False))
    @common_utils.parametrize("enable_kernel_context_guard", (True, False))
    def test_aoti_profiler(self, enable_kernel_context_guard, enable_kernel_profile):
        # basic addmm model
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        if sys.platform not in ["linux", "win32"]:
            raise unittest.SkipTest(
                "enable_kernel_profile only supported on linux and win32"
            )

        M = 8
        N = 6
        K = 16
        model = Model(N, K, self.device)
        batch = 2
        a = torch.randn(batch, M, K, device=self.device)
        example_inputs = (a,)
        kernel_calls = (
            f"aoti_torch_{GPU_TYPE}_addmm_out"
            if self.device == GPU_TYPE
            else "aoti_torch_cpu_addmm_out"
        )
        with config.patch(
            {
                "cpp.enable_kernel_profile": enable_kernel_profile,
                "cpp.enable_kernel_context_guard": enable_kernel_context_guard,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            shim_fn_codes = f'RAIIAtenRecordFunctionHandle .*\\("{kernel_calls}"'
            if enable_kernel_profile:
                if enable_kernel_context_guard:
                    FileCheck().check("KernelContextGuard").run(code)
                else:
                    FileCheck().check_not("KernelContextGuard").run(code)
                FileCheck().check_regex(shim_fn_codes).run(code)
            else:
                FileCheck().check_not("RAIIAtenRecordFunctionHandle").check_not(
                    "KernelContextGuard"
                ).run(code)

            self.check_model(Model(N, K, self.device), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    @common_utils.parametrize("enable_kernel_profile", (True, False))
    def test_aoti_profiler_proxy_executor(self, enable_kernel_profile):
        """Test RAIIAtenRecordFunctionHandle profiling for AOT ProxyExecutor path.

        Custom ops are not in the c-shim so they go through FallbackKernel ->
        proxy_executor in AOT mode. This verifies profiling is emitted around
        aoti_torch_proxy_executor_call_function.
        """

        if sys.platform not in ["linux", "win32"]:
            raise unittest.SkipTest(
                "enable_kernel_profile only supported on linux and win32"
            )

        with torch.library._scoped_library("proftest", "FRAGMENT") as lib:
            torch.library.define(
                "proftest::add_one",
                "(Tensor a) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl(
                "proftest::add_one", "CompositeExplicitAutograd", lib=lib
            )
            @torch.library.register_fake("proftest::add_one", lib=lib)
            def add_one_impl(a: torch.Tensor) -> torch.Tensor:
                return a + 1

            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.proftest.add_one(x)

            example_inputs = (torch.randn(4, 4, device=self.device),)
            with config.patch({"cpp.enable_kernel_profile": enable_kernel_profile}):
                _, code = run_and_get_cpp_code(
                    AOTIRunnerUtil.compile, Model(), example_inputs
                )
                FileCheck().check("aoti_torch_proxy_executor_call_function").run(code)
                if enable_kernel_profile:
                    # Anchored on the handle's own name and ordered against the
                    # call, so an unrelated record elsewhere cannot satisfy it.
                    FileCheck().check(
                        "RAIIAtenRecordFunctionHandle record_proftest_add_one_default_("
                    ).check("aoti_torch_proxy_executor_call_function").run(code)
                else:
                    FileCheck().check_not("RAIIAtenRecordFunctionHandle").run(code)

                self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        config.triton.native_matmul, "different kernel name when native matmul"
    )
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_input_shapes(self):
        # Verify that kernel profiling records tensor input shapes,
        # scalar args, output handles, and ReinterpretView logical shapes.
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                # addmm: exercises scalar args (alpha, beta) and output handle
                out = torch.nn.functional.linear(a, self.weight, self.bias)
                # mm with transposed view: exercises ReinterpretView input path
                return torch.mm(out.t(), a)

        M = 8
        N = 6
        K = 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            # Verify that tensor inputs are converted to IValues for
            # shape recording (3-arg RAIIAtenRecordFunctionHandle form).
            FileCheck().check("aoti_torch_tensor_to_ivalue").run(code)
            # Verify dummy scalar IValues are generated for non-tensor args.
            FileCheck().check("aoti_torch_int64_to_ivalue").run(code)
            FileCheck().check("std::vector<C10IValueHandle>").run(code)
            # Verify output tensor is included in IValues for out-variant
            # kernels.
            FileCheck().check_regex(r"tmp_.*_output\b").run(code)
            # Verify ReinterpretView inputs use reinterpret_tensor_wrapper
            # for correct logical shapes in profiling.
            FileCheck().check("reinterpret_tensor_wrapper").run(code)

            self.check_model(Model(N, K, self.device), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_conv_input_shapes(self):
        # Convolution is a single-output ExternKernelAlloc, so it flows through
        # the alloc codegen path; verify its tensor inputs are recorded with
        # shapes when profiling is enabled (3-arg RAIIAtenRecordFunctionHandle
        # with an IValue vector).
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 6, kernel_size=3, padding=1).to(device)

            def forward(self, x):
                return self.conv(x)

        model = Model(self.device)
        x = torch.randn(2, 3, 16, 16, device=self.device)
        example_inputs = (x,)
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            # Conv tensor inputs are converted to IValues for shape recording,
            # collected into a vector, and passed to the record function.
            FileCheck().check("aoti_torch_tensor_to_ivalue").run(code)
            FileCheck().check("std::vector<C10IValueHandle>").run(code)
            FileCheck().check("RAIIAtenRecordFunctionHandle").run(code)

            # Conv on CUDA uses TF32, which differs from the fp32 reference by
            # ~1e-3; the profiling assertions above are this test's focus.
            self.check_model(Model(self.device), example_inputs, atol=1e-2, rtol=1e-2)

    @skip_if_device(
        lambda device: device == "xpu", "XPU has no fused fp32 SDPA backend"
    )
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_multi_output_fallback_input_shapes(self):
        # A tuple-returning fallback (scaled_dot_product_attention) is the
        # representative kernel reaching generate_c_shim_fallback_kernel;
        # zero-output and dict-returning fallbacks route there too. Its q/k/v
        # are transposed views, so this pins down that the recorded shapes are
        # the logical view shapes and not the base buffers.
        #
        # A fused backend is required: without one SDPA decomposes to math and
        # emits no extern shim. CPU always has one; XPU has no fp32 fused path.
        if self.device == "xpu":
            raise unittest.SkipTest("XPU has no fused fp32 SDPA backend")
        if self.device != "cpu" and not (
            PLATFORM_SUPPORTS_FLASH_ATTENTION or PLATFORM_SUPPORTS_MEM_EFF_ATTENTION
        ):
            raise unittest.SkipTest("Some archs don't support fused SDPA")

        class Model(torch.nn.Module):
            def forward(self, q, k, v):
                # transpose() makes each operand a ReinterpretView whose logical
                # shape differs from its base buffer.
                return torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )

        example_inputs = tuple(
            torch.randn(4, 8, 2, 16, device=self.device) for _ in range(3)
        )
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            # The handle must be the reinterpret expression, not a bare buffer
            # name: a base-buffer handle would record the wrong shape while
            # still looking populated to a trace consumer. The IValue variable
            # carries the shim name, so match it in the same line to pin the
            # assertion to this kernel rather than any transposed GEMM.
            FileCheck().check_regex(
                r"aoti_torch_tensor_to_ivalue\(wrap_with_raii_handle_if_needed\("
                r"reinterpret_tensor_wrapper.*"
                r"tmp_aoti_torch_\w*scaled_dot_product\w*_input_0\)"
            ).run(code)
            FileCheck().check("RAIIAtenRecordFunctionHandle").run(code)

            self.check_model(Model(), example_inputs)

    @skip_if_device(
        lambda device: device != "cpu", "aten.cat only falls back to ATen for cpu uint8"
    )
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_tensor_list_input_shapes(self):
        # A tensor-list fallback collapses its whole list into a single codegen
        # arg, so the profiling handles for its ReinterpretView inputs have no
        # positional correspondence with the kernel's args.
        if self.device != "cpu":
            raise unittest.SkipTest("aten.cat only falls back to ATen for cpu uint8")

        class Model(torch.nn.Module):
            def forward(self, a, b, c, d):
                # Slicing makes every list element a ReinterpretView, and four
                # elements outnumber the kernel's args.
                return torch.cat([a[:, :2], b[:, :2], c[:, :2], d[:, :2]], dim=1)

        example_inputs = tuple(
            torch.randint(0, 255, (4, 8), dtype=torch.uint8, device=self.device)
            for _ in range(4)
        )
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            FileCheck().check("aoti_torch_cpu_cat").run(code)
            # A handle for the fourth input proves the handles are derived per
            # input: the kernel's args collapse the whole list into a single
            # entry, so a positional args lookup cannot reach index 3.
            FileCheck().check("tmp_aoti_torch_cpu_cat_input_3").run(code)
            # The IValue variable name is built from the loop index alone, so
            # pin the handle expression too: the slices must be recorded as
            # reinterpret views rather than their base buffers.
            FileCheck().check(
                "aoti_torch_tensor_to_ivalue(wrap_with_raii_handle_if_needed("
                "reinterpret_tensor_wrapper"
            ).run(code)
            FileCheck().check("RAIIAtenRecordFunctionHandle").run(code)

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_repeated_kernel_numel(self):
        # When enable_kernel_profile is on, each kernel call is wrapped in its
        # own {} scope block. If the same kernel is called multiple times with
        # symbolic numel, the int64_t declaration must be emitted each time
        # (not just on first use) since prior declarations go out of scope.
        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                return torch.cat([x, y, z], dim=0)

        example_inputs = tuple(torch.randn(4, 8, device=self.device) for _ in range(3))
        dim0 = Dim("dim0", min=1, max=32)
        dynamic_shapes = {"x": {0: dim0}, "y": {0: dim0}, "z": {0: dim0}}

        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile,
                Model(),
                example_inputs,
                dynamic_shapes=dynamic_shapes,
            )
            # Every kernel in this model is wrapped in a profiling block, so
            # each of the repeated calls must declare the numel rather than
            # assign it. The rule is per block, not global: a numel emitted at
            # function scope is declared once and assigned thereafter.
            if self.device == GPU_TYPE:
                numel_lines = [
                    line.strip()
                    for line in code.splitlines()
                    if re.match(r"^\s*(int64_t )?triton_\w*numel = ", line)
                ]
                self.assertTrue(numel_lines)
                for line in numel_lines:
                    self.assertTrue(
                        line.startswith("int64_t "),
                        f"numel emitted inside a profiling block must be "
                        f"declared, not assigned: {line}",
                    )

            self.check_model(
                Model(),
                example_inputs,
                dynamic_shapes=dynamic_shapes,
            )

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_scatter_fallback_arg_order(self):
        # scatter_reduce keeps `dim` between its tensors:
        #   (Tensor self, int dim, Tensor index, Tensor src, str reduce,
        #    *, bool include_self)
        # Its wrapper hook reorders the node's inputs and constants to reach
        # that order, so the profiling record has to be built alongside the
        # call. The shared builder walks inputs then constants, which would
        # put all three tensors first and leave `dim` among the placeholders.
        class Model(torch.nn.Module):
            def forward(self, inp, index, src):
                # "prod" is not the reduction inductor can inline, so this
                # lowers to the ATen fallback.
                return torch.scatter_reduce(inp, 1, index, src, reduce="prod")

        example_inputs = (
            torch.randn(3, 5, device=self.device),
            torch.tensor([[0, 1, 2, 0]], device=self.device, dtype=torch.int64),
            torch.randn(2, 5, device=self.device),
        )

        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, r"aoti_torch_\w*scatter_reduce\w*"),
                ["tensor", "scalar", "tensor", "tensor", "scalar", "scalar"],
            )

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_records_schema_arg_order(self):
        # index_reduce interleaves non-tensor and tensor arguments:
        #   (Tensor self, int dim, Tensor index, Tensor source, str reduce,
        #    *, bool include_self)
        # Partitioning a kernel's arguments into tensors and constants loses
        # that interleaving, so the recording has to be rebuilt from the
        # schema. Assert the exact sequence, not just the count: a recording
        # that lists all three tensors first has the right length but reports
        # every shape against the wrong argument.
        class Model(torch.nn.Module):
            def forward(self, x, index, source):
                return x.index_reduce(0, index, source, "prod", include_self=False)

        example_inputs = (
            torch.randn(4, 8, device=self.device),
            torch.tensor([0, 2, 1], device=self.device, dtype=torch.int64),
            torch.randn(3, 8, device=self.device),
        )
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, r"aoti_torch_\w*_index_reduce"),
                ["tensor", "scalar", "tensor", "tensor", "scalar", "scalar"],
            )

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_records_unprovided_default_args(self):
        # _embedding_bag_forward_only takes nine arguments and the lowering
        # provides only the three tensors, leaving the rest to their defaults.
        # The shim call still passes all nine, so the recording must too;
        # otherwise a consumer reading positionally attributes the shapes to
        # the wrong arguments of every later kernel in the trace.
        class Model(torch.nn.Module):
            def forward(self, weight, indices, offsets):
                return torch.nn.functional.embedding_bag(
                    indices, weight, offsets, mode="sum"
                )

        example_inputs = (
            torch.randn(10, 4, device=self.device),
            torch.tensor([1, 2, 4, 5, 4, 3, 2, 9], device=self.device),
            torch.tensor([0, 4], device=self.device, dtype=torch.int64),
        )
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(
                    code, r"aoti_torch_\w*__embedding_bag_forward_only"
                ),
                ["tensor"] * 3 + ["scalar"] * 6,
            )

            self.check_model(Model(), example_inputs)

    @skip_if_device(
        lambda device: device != "cpu", "searchsorted only falls back to ATen for cpu"
    )
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_records_kwarg_only_tensor_once(self):
        # searchsorted's `sorter` is a keyword-only tensor:
        #   (Tensor sorted_sequence, Tensor self, *, bool out_int32,
        #    bool right, str? side, Tensor? sorter)
        # It is both a tensor input and a keyword argument, so it is the case
        # that gets recorded twice -- once with its real shape and once as a
        # placeholder -- unless every schema argument is visited exactly once.
        if self.device != "cpu":
            raise unittest.SkipTest("searchsorted only falls back to ATen for cpu")

        class Model(torch.nn.Module):
            def forward(self, sequence, values, sorter):
                return torch.searchsorted(sequence, values, sorter=sorter)

        example_inputs = (
            torch.tensor([[1.0, 3.0, 5.0, 7.0]], device=self.device),
            torch.tensor([[2.0, 6.0]], device=self.device),
            torch.tensor([[0, 1, 2, 3]], device=self.device, dtype=torch.int64),
        )
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, r"aoti_torch_\w*_searchsorted_Tensor"),
                ["tensor", "tensor", "scalar", "scalar", "scalar", "tensor"],
            )

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_aoti_profiler_records_kwarg_supplied_positional_args_once(self):
        # convolution has nine positional arguments and no keyword-only ones,
        # but the lowering supplies everything after `weight` by keyword, so
        # they reach the kernel through both its keyword list and the
        # fill-in-defaults path. They must still be recorded once each.
        # The convolution is bias-free so that the recording is the same on
        # every device: with a bias, CUDA folds it into a separate epilogue
        # and passes none to the kernel while CPU passes the tensor.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    3, 6, kernel_size=3, padding=1, bias=False
                ).to(device)

            def forward(self, x):
                return self.conv(x)

        example_inputs = (torch.randn(2, 3, 16, 16, device=self.device),)
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(self.device), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, r"aoti_torch_\w*_convolution"),
                ["tensor"] * 2 + ["scalar"] * 7,
            )

            # Conv on CUDA uses TF32, which differs from the fp32 reference by
            # ~1e-3; the profiling assertion above is this test's focus.
            self.check_model(Model(self.device), example_inputs, atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_scatter_fallback(self):
        # Scatter fallback kernels use a separate codegen path
        # (_generate_scatter_fallback) that must also be wrapped in
        # KernelContextGuard and RAIIAtenRecordFunctionHandle profiling
        # blocks when profiling is enabled.  RAIIAtenRecordFunctionHandle
        # is what actually creates the RecordFunction / External id linkage.
        #
        # "prod" is what forces the ATen fallback: use_scatter_fallback takes
        # neither None nor the reduction inductor can inline.
        class Model(torch.nn.Module):
            def forward(self, inp, index, src):
                return torch.scatter_reduce(inp, 1, index, src, reduce="prod")

        example_inputs = (
            torch.randn(3, 5, device=self.device),
            torch.tensor([[0, 1, 2, 0]], device=self.device, dtype=torch.int64),
            torch.randn(2, 5, device=self.device),
        )

        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": True,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            # Anchored to the scatter kernel: both strings appear around every
            # profiled kernel, so a bare FileCheck would pass without the
            # fallback being wrapped at all. The inner alternative refuses a
            # line that closes a block, so the record has to be inside the
            # same braces as the guard rather than merely after it.
            scatter = re.search(
                r"\{\s*KernelContextGuard[^\n]*\n(?:(?!\s*\}).*\n)*?\s*"
                r'RAIIAtenRecordFunctionHandle \w+\("(aoti_torch_\w*scatter_reduce\w*)"',
                code,
            )
            self.assertIsNotNone(scatter, "scatter fallback is not inside a guard")

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    @unittest.skipIf(
        not has_triton_tensor_descriptor_host_tma(),
        "requires the persistent TMA matmul template",
    )
    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_scope_is_a_scope_for_workspace_reuse(self):
        # A profiling block is a real C++ scope, but buffer reuse is planned
        # over a flat line list. Two persistent-TMA matmuls each allocate and
        # free a TMA descriptor workspace inside their own block, and the two
        # share a reuse key, so without the block being a planning boundary the
        # second block gets `auto workspace_n = std::move(workspace_m);`
        # naming a variable the first block already destroyed.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")
        if not IS_BIG_GPU:
            raise unittest.SkipTest("requires modern GPU to run max-autotune")
        if not has_triton_tensor_descriptor_host_tma():
            # Pinning the choice below removes every other candidate, so an
            # accelerator without the template would fail rather than skip.
            raise unittest.SkipTest("requires the persistent TMA matmul template")

        class Model(torch.nn.Module):
            def forward(self, a, b, c, d):
                return torch.mm(a, b), torch.mm(c, d)

        example_inputs = tuple(
            torch.randn(2048, 2048, device=self.device, dtype=torch.bfloat16)
            for _ in range(4)
        )

        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                # Pin the choice: the workspace only exists on the TMA
                # template, and which template wins is a timing outcome.
                "test_configs.autotune_choice_name_regex": (
                    "mm_persistent_tma|blackwell_ws_persistent_tma"
                ),
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            # Building at all is the property under test -- the regression is
            # a name that went out of scope. Assert the workspace is really
            # there, so a future path that stops emitting one cannot make this
            # pass with nothing exercised.
            self.assertIn("workspace", code)
            # Reuse itself stays legal within a block, and between the buffers
            # the scheduler allocates outside one; only a source declared in an
            # earlier block is the defect.
            for reused, source in re.findall(r"auto (\w+) = std::move\((\w+)\);", code):
                same_block = code[
                    code.rindex("{", 0, code.index(f"auto {reused} = std::move")) :
                ]
                self.assertIn(
                    source,
                    same_block[: same_block.index(f"auto {reused} = std::move")],
                    f"{reused} reuses {source} declared in an earlier scope",
                )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_scope_hoists_per_graph_workspace(self):
        # A ZERO_PER_GRAPH workspace -- the cooperative reduction semaphores --
        # is allocated once at first use and never freed, so its declaration
        # has to sit outside the profiling block of whichever kernel needed it
        # first; every later kernel names it from a different block.
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return a.sum(dim=1), b.sum(dim=1)

        # Different shapes, so the two reductions cannot fuse into one kernel
        # and the second really does name the semaphores from another block.
        # Non-negative inputs: a cooperative reduction splits the sum
        # last_power_of_2(SM count) // xnumel ways, so the summation order --
        # and with it the last few bits of the result -- follows the GPU. Over
        # half a million signed samples the sum is small next to the terms and
        # that reordering exceeds the default float32 tolerance against eager;
        # over non-negative ones there is no cancellation to amplify it.
        example_inputs = (
            torch.rand(4, 524288, device=self.device),
            torch.rand(6, 262144, device=self.device),
        )

        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": True,
                "triton.cooperative_reductions": True,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            semaphores = re.search(r"RAIIAtenTensorHandle (semaphores\w*)\(", code)
            self.assertIsNotNone(semaphores, "no semaphores workspace was emitted")
            # Anchored on the guard, since a brace on its own line is also how
            # every kernel definition in the preamble opens.
            blocks = list(re.finditer(r"\{\s*KernelContextGuard", code))
            self.assertGreaterEqual(
                len(blocks), 2, "expected a profiling block for each kernel"
            )
            # A later kernel naming the semaphores from its own block is what
            # makes the hoist necessary; without that this would pass on a
            # declaration that never had to outlive anything.
            self.assertIn(
                semaphores.group(1),
                code[blocks[1].start() :],
                "no kernel past the first names the semaphores",
            )
            # The declaration is hoisted in front of whichever block asks for
            # the semaphores first, which need not be the first block in the
            # file; what has to hold is that no block still has it open.
            enclosing = [m for m in blocks if m.start() < semaphores.start()]
            if enclosing:
                since_block = code[enclosing[-1].start() : semaphores.start()]
                self.assertEqual(
                    since_block.count("{") - since_block.count("}"),
                    0,
                    "semaphores workspace is declared inside a profiling block",
                )

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_index_put_fallback(self):
        # index_put_(Tensor(a!) self, Tensor?[] indices, Tensor values,
        #            bool accumulate). The index list is spread across the
        # node's inputs and holds a None for every unindexed dimension, so the
        # record has to be built alongside the call: the shared builder walks
        # inputs then constants and would report (self, values, index,
        # accumulate) with the hole dropped.
        class Model(torch.nn.Module):
            def forward(self, x, mask, values):
                out = x.clone()
                # Indexing only the second dimension puts a None in the index
                # list; the boolean index is what forces the ATen fallback, on
                # either device.
                out[:, mask] = values
                return out

        example_inputs = (
            torch.randn(4, 5, device=self.device),
            torch.tensor([True, False, True, False, True], device=self.device),
            torch.randn(4, 1, device=self.device),
        )

        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, "aoti_torch_index_put_out"),
                ["tensor", "scalar", "tensor", "tensor", "scalar"],
            )

            self.check_model(Model(), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_template_kernel(self):
        # A max-autotune GEMM is emitted by codegen_template, which writes its
        # own call line rather than going through the node schedule the
        # ordinary kernels are wrapped from. Under max-autotune these carry
        # most of the GPU time, so one left unwrapped costs the trace its
        # kernel context exactly where it matters.
        on_gpu = self.device == GPU_TYPE
        if on_gpu and not IS_BIG_GPU:
            raise unittest.SkipTest("requires modern GPU to run max-autotune")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # No bias, so the GEMM is the whole graph and the template
                # kernel is the only kernel a guard could name.
                self.linear = torch.nn.Linear(64, 64, bias=False)

            def forward(self, x):
                return self.linear(x)

        example_inputs = (torch.randn(32, 64, device=self.device),)
        # ATEN is left out of the backend list so the GEMM has to lower to a
        # template.
        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON" if on_gpu else "CPP",
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model().to(self.device), example_inputs
            )
            guarded = sorted(set(re.findall(r'KernelContextGuard _ctx\("(\w+)"', code)))
            # The graph is the one GEMM, so anything else carrying a guard
            # would let the name check below pass on a kernel that is not the
            # template -- on CPU especially, where an ordinary fused kernel
            # shares the `cpp_` prefix and is guarded from CppScheduling.flush.
            self.assertEqual(len(guarded), 1, f"expected one guarded kernel: {guarded}")
            prefix = "triton_tem_" if on_gpu else "cpp_"
            self.assertTrue(
                guarded[0].startswith(prefix),
                f"template kernel is not inside a guard; guarded: {guarded}",
            )

            self.check_model(Model().to(self.device), example_inputs)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_every_kernel_has_context(self):
        # The point of the guard is that a kernel launch can be attributed, so
        # the property worth asserting is the absence of an exception: every
        # kernel the wrapper calls is named by a KernelContextGuard. The model
        # mixes the codegen paths that write their own call line -- a
        # max-autotune template, a pointwise kernel and a reduction.
        on_gpu = self.device == GPU_TYPE
        if on_gpu and not IS_BIG_GPU:
            raise unittest.SkipTest("requires modern GPU to run max-autotune")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(256, 256, bias=False)

            def forward(self, x, y):
                z = self.linear(x).relu()
                return z + y, z.sum(dim=0)

        example_inputs = (
            torch.randn(256, 256, device=self.device),
            torch.randn(256, 256, device=self.device),
        )
        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON" if on_gpu else "CPP",
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model().to(self.device), example_inputs
            )
            # Only what the wrapper itself launches. A Triton kernel is reached
            # through its generated `call_` launcher; a C++ one through the
            # `extern "C"` symbol define_kernel keys on. A template's internal
            # helpers -- a micro-gemm and its inner kernel -- are called from
            # inside the kernel body, which no guard covers or should.
            if on_gpu:
                launched = set(re.findall(r"\bcall_(triton_\w+)\(", code))
            else:
                launched = set(
                    re.findall(r'extern "C"[^;{]*?\bvoid\s+(cpp_\w+)\s*\(', code)
                )
            guarded = set(re.findall(r'KernelContextGuard _ctx\("([^"]+)"', code))
            self.assertTrue(launched, "no kernels were generated")
            unguarded = sorted(launched - guarded)
            if unguarded:
                raise AssertionError(
                    f"kernels emitted with no context guard: {unguarded}"
                )

    @skip_if_device(
        lambda device: device == "cpu", "device copy requires a non-cpu device"
    )
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    def test_kernel_profile_device_copy_records_destination(self):
        # copy_(Tensor(a!) self, Tensor src, bool non_blocking). The
        # destination is the node's own output rather than one of its inputs,
        # so metadata derived from inputs alone would record src in self's
        # place and drop the destination.
        if self.device == "cpu":
            raise unittest.SkipTest("device copy requires a non-cpu device")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.to("cpu") + 1

        example_inputs = (torch.randn(8, 8, device=self.device),)
        with config.patch({"cpp.enable_kernel_profile": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual(
                profiled_ivalue_kinds(code, "aoti_torch_copy_"),
                ["tensor", "tensor", "scalar"],
            )
            # Both entries are tensors, so the kinds alone would also accept
            # the source in the destination's slot. Pin the first recorded
            # handle to the first argument of the call it belongs to.
            recorded = re.search(
                r"aoti_torch_tensor_to_ivalue\((\w+), &tmp_aoti_torch_copy__input_0\)",
                code,
            )
            self.assertIsNotNone(recorded, "no destination entry was recorded")
            called = re.search(r"aoti_torch_copy_\((\w+),", code)
            self.assertIsNotNone(called, "no aoti_torch_copy_ call was emitted")
            self.assertEqual(recorded.group(1), called.group(1))

            self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    def test_aoti_user_defined_triton_kernel_profiling(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                out = torch.zeros_like(x)
                add_kernel[(4,)](x, y, out, n_elements=4, BLOCK_SIZE=16)
                return out

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )

        with (
            config.patch({"cpp.enable_kernel_profile": True}),
            torch.profiler.profile(
                record_shapes=True,
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    getattr(torch.profiler.ProfilerActivity, GPU_TYPE.upper()),
                ],
            ) as prof,
        ):
            self.check_model(Model(), example_inputs)
        with common_utils.TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                import json

                j = json.load(f)
                op_events = [
                    e
                    for e in j["traceEvents"]
                    if e.get("name", "") == "kernels_.add_kernel_0"
                ]
                self.assertEqual(len(op_events), 1)
                self.assertEqual(
                    op_events[0]["args"].get("Input Args", ""),
                    ["in_ptr0", "in_ptr1", "out_ptr", "n_elements"],
                )

    @_requires_non_mps_gpu
    def test_aoti_user_defined_triton_kernel_python_float_arg_signature_matches_triton(
        self,
    ):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        from triton.runtime.jit import mangle_type

        class Model(torch.nn.Module):
            def forward(self, x, y):
                out = torch.empty_like(x)
                n_elements = out.numel()
                add_kernel_with_scaling[(n_elements,)](
                    x,
                    y,
                    out,
                    n_elements,
                    0.5,
                    BLOCK_SIZE=16,
                )
                return out

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )

        _, code = run_and_get_cpp_code(AOTIRunnerUtil.compile, Model(), example_inputs)
        signature_to_cpp_type = {"fp32": "float", "fp64": "double"}
        expected_cpp_type = signature_to_cpp_type[mangle_type(0.5)]
        expected_signature = mangle_type(0.5)
        self.assertIn(f"'scaling_factor': '{expected_signature}'", code)
        self.assertRegex(code, rf"\b{expected_cpp_type}\s+scaling_factor[,\s)]")
        self.assertRegex(
            code, rf"\b{expected_cpp_type}\s+var_\d+\s*=\s*scaling_factor;"
        )
        self.assertIn(
            "call_add_kernel_with_scaling_0(arg0_1, arg1_1, buf0, 16, 0.5", code
        )
        if expected_cpp_type != "double":
            self.assertNotRegex(code, r"\bdouble\s+scaling_factor[,\s)]")
            self.assertNotRegex(code, r"\bdouble\s+var_\d+\s*=\s*scaling_factor;")

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_aoti_debug_printer_user_defined_triton_kernel(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                out = torch.zeros_like(x)
                add_kernel[(4,)](x, y, out, n_elements=4, BLOCK_SIZE=16)
                return out

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )

        kernel_calls = [
            ("add_kernel_0", 3),
        ]

        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            # check the c shim print_tensor_handle call is triggered by the config and injected the cpp output code as expected
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)
            # check the codegen for debug printing around the actual kernel call is expected
            for kernel_call, count in kernel_calls:
                FileCheck().check_count(
                    f"before_launch - {kernel_call}",
                    count,
                ).run(code)
                FileCheck().check_count(
                    f"after_launch - {kernel_call}",
                    count,
                ).run(code)

    @skip_if_device(lambda device: device != "cpu", "cpu test case only")
    def test_aoti_debug_printer_cpp_kernel(self):
        if self.device != "cpu":
            raise unittest.SkipTest("cpu test case only")

        # a simple cpp kernel test case for testing the debug printer codegen
        # on cpp kernel cpu device.
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                t = torch.tensor(x.size(-1), device="cpu", dtype=torch.float)
                t = torch.sqrt(t * 3)
                return x * t

        example_inputs = (torch.randn(4, 4, device="cpu"),)

        kernel_calls = [
            ("cpp_fused_mul_sqrt_0", 2),
        ]

        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            # check the c shim print_tensor_handle call is triggered by the config and injected the cpp output code as expected
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)
            # check the codegen for debug printing around the actual kernel call is expected
            for kernel_call, count in kernel_calls:
                FileCheck().check_count(
                    f"before_launch - {kernel_call}",
                    count,
                ).run(code)
                FileCheck().check_count(
                    f"after_launch - {kernel_call}",
                    count,
                ).run(code)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_aoti_debug_printer_sym_inputs(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        from torch.testing._internal.triton_utils import add_kernel

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                maxlen = max(x.item(), 512)
                a = torch.ones(maxlen, device=GPU_TYPE)
                b = torch.ones(maxlen, device=GPU_TYPE)
                out = torch.zeros_like(a)
                # unbacked symint in grid
                add_kernel[(1, 1, maxlen)](a, b, out, maxlen, 32)
                return out

        example_inputs = (torch.randint(high=1024, size=(1,), device=self.device),)

        expected_scalar_args = [
            "triton_poi_fused_zeros_like_0_xnumel",
            "triton_poi_fused_ones_1_xnumel",
            f"std::max(static_cast<int64_t>(512{INT64_LITERAL_SUFFIX}), static_cast<int64_t>(u0))",
        ]

        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, Model(), example_inputs
            )
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)
            for scalar in expected_scalar_args:
                FileCheck().check_count(
                    f"{scalar}",
                    2,
                ).run(code)

    @_requires_non_mps_gpu
    @unittest.skipIf(not PLATFORM_SUPPORTS_FP8, f8_msg)
    def test_aoti_debug_printer_fp8_dtype(self):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.out_dtype = dtype

            def forward(self, x, weight, bias, scale_a, scale_b):
                weight = weight.to(e4m3_type)
                output = torch._scaled_mm(
                    x,
                    weight,
                    bias=input_bias,
                    out_dtype=self.out_dtype,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )
                return output

        dtype = torch.float16

        a_scale = torch.Tensor([1.0]).to(device=GPU_TYPE)
        b_scale = torch.Tensor([1.0]).to(device=GPU_TYPE)
        input_bias = torch.rand(32, device=GPU_TYPE, dtype=dtype)
        weight_shape = (32, 16)
        weight = torch.rand(*weight_shape, device=GPU_TYPE, dtype=dtype).T
        a_inverse_scale = 1 / a_scale
        b_inverse_scale = 1 / b_scale

        x_shape = (16, 16)
        x = torch.rand(*x_shape, device=GPU_TYPE, dtype=dtype).to(e4m3_type)

        kernel_calls = [
            (f"aoti_torch_{GPU_TYPE}__scaled_mm_out", 5),
        ]

        # test default debug printing all tensor values codegen
        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile,
                Model(dtype),
                (x, weight, input_bias, a_inverse_scale, b_inverse_scale),
            )

            # check the c shim print_tensor_handle call is triggered by the config and injected the cpp output code as expected
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)

            # check the codegen for debug printing around the actual kernel call is expected and float8 dtype is printed as expected
            for kernel_call, count in kernel_calls:
                FileCheck().check_count(
                    f"before_launch - {kernel_call}",
                    count,
                ).run(code)
                FileCheck().check_count(
                    f"after_launch - {kernel_call}",
                    count,
                ).run(code)

    def test_aoti_debug_printer_save_dir(self):
        # SAVE_ONLY dumps each intermediate tensor through the
        # aoti_torch_save_tensor_handle C shim at runtime, so this has to run the
        # compiled model rather than only inspect the generated code.
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + torch.nn.functional.relu(y)

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )
        model = Model()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # A directory that does not exist yet, so the shim creates it. Anything
            # written beside it rather than inside means the filename got
            # concatenated onto the directory name instead of joined onto it.
            save_dir = os.path.join(tmp_dir, "aoti_dump")
            with (
                config.patch({"aot_inductor.debug_intermediate_value_printer": "1"}),
                patch.dict(os.environ, {"AOTI_TORCH_SAVE_DIR": save_dir}),
            ):
                AOTIRunnerUtil.run(model, example_inputs)

            self.assertEqual(os.listdir(tmp_dir), ["aoti_dump"])
            dumps = os.listdir(save_dir)
            self.assertTrue(len(dumps) > 0)
            self.assertTrue(all(name.endswith(".pt") for name in dumps))
            self.assertTrue(
                isinstance(torch.load(os.path.join(save_dir, dumps[0])), torch.Tensor)
            )

        # Unset, the dumps keep landing in <cwd>/tmp/aoti_torch, which schedulers
        # collecting a job's working directory rely on. This process already ran
        # with the variable set, so it also pins that the shim rereads the
        # environment per call instead of caching the first value it saw.
        with tempfile.TemporaryDirectory() as cwd, set_cwd(cwd):
            with (
                config.patch({"aot_inductor.debug_intermediate_value_printer": "1"}),
                patch.dict(os.environ),
            ):
                os.environ.pop("AOTI_TORCH_SAVE_DIR", None)
                AOTIRunnerUtil.run(model, example_inputs)

            self.assertEqual(os.listdir(os.path.join(cwd, "tmp")), ["aoti_torch"])
            self.assertTrue(len(os.listdir(os.path.join(cwd, "tmp", "aoti_torch"))) > 0)

    @skip_if_device(lambda device: device not in ["cuda", "xpu"], "requires CUDA/XPU")
    def test_aoti_debug_printing_model_inputs_codegen(self):
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("requires CUDA/XPU")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b, c):
                x = a * 3.14
                y = torch.addmm(c, x, b)
                z = torch.nn.functional.gelu(y)
                return z

        example_inputs = (
            torch.randn(10, 20, device=GPU_TYPE),
            torch.randn(20, 30, device=GPU_TYPE),
            torch.randn(10, 30, device=GPU_TYPE),
        )
        model = Model()
        kernel_calls = [
            ("aoti_model_inputs", 3),
        ]

        with config.patch({"aot_inductor.debug_intermediate_value_printer": "2"}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            self.assertEqual("aoti_torch_print_tensor_handle" in code, True)

            # check if the triton kernel is printed as comment
            self.assertEqual("def triton_" in code, True)

            # check the codegen for debug printing around aoti model inputs is expected
            for kernel_call, count in kernel_calls:
                FileCheck().check_count(
                    f"{kernel_call}",
                    count,
                ).run(code)

    def test_size_from_multi_output(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                _x, _i = torch.unique(x, sorted=True, return_inverse=True)
                _x = _x.detach().clone()
                return self.relu(_x), _i

        example_inputs = (torch.randn(8, device=self.device),)
        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @dynamo_config.patch({"capture_scalar_outputs": True})
    def test_sym_i64_input_codegen(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        from torch.testing._internal.triton_utils import add_kernel

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                x_symint = x.item()
                a = torch.ones(x_symint, device=GPU_TYPE)
                b = torch.ones(x_symint, device=GPU_TYPE)
                out = torch.zeros_like(a)
                # unbacked symint in grid
                add_kernel[(1, 1, x_symint)](a, b, out, x_symint, 32)
                return out

        example_inputs = (
            torch.randint(high=1024, size=(1,), device=self.device, dtype=torch.int32),
        )
        # This simple unit test case model generates two triton kernels:
        # 1. triton_poi_fused_ones_1:
        # triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i64'}
        # 2. add_kernel:
        # triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i64'}
        # input u0 was defined as int32_t initially, verify for every kernel var args downstream,
        # it gets explicitly declared using its data types in the cpp wrapper codegen code.
        expected_scalar_args = [
            "buf3, u0",
            "buf4, u0",
            "buf4, buf5, buf3, u0",
        ]
        if full_aoti_runtime_assert():
            # we'll have one more assertion
            expected_scalar_args = [
                "buf4, u0",
                "buf5, u0",
                "buf5, buf6, buf4, u0",
            ]
        # check the new behavior of codegen is expected
        result, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile, Model(), example_inputs
        )
        for scalar_line in expected_scalar_args:
            FileCheck().check_count(
                scalar_line,
                1,
            ).run(code)
        self.check_model(Model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_input_codegen_with_sympy_expr(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class MyModel(torch.nn.Module):
            def forward(self, getitem_54, getitem_52, getitem_19, values_2, offsets):
                bitwise_or = torch.bitwise_or(getitem_54, getitem_52)
                combined = torch.cat([getitem_19, values_2], dim=0)
                add = combined + bitwise_or

                sliced = values_2[:-1] + offsets
                return add, sliced

        inps = (
            torch.randint(0, 1, (240,), device=GPU_TYPE, dtype=torch.uint8),
            torch.randint(0, 1, (240,), device=GPU_TYPE, dtype=torch.uint8),
            torch.randn((192,), device=GPU_TYPE),
            torch.randn((48,), device=GPU_TYPE),
            torch.randint(0, 100, (47,), device=GPU_TYPE, dtype=torch.uint8),
        )

        dim = torch.export.Dim("dimensionality")
        derived_dim = 2 * dim
        spec = {
            "getitem_54": (Dim.AUTO,),  # [s33 + 2*s40 + 1]
            "getitem_52": (Dim.AUTO,),  # [s33 + 2*s40 + 1]
            "getitem_19": (derived_dim,),  # [2*s40]
            "values_2": (Dim.AUTO,),  # [s33 + 1]
            "offsets": (Dim.AUTO,),  # [s33]
        }

        self.check_model(MyModel(), inps, dynamic_shapes=spec)

    def test_input_codegen_solves_symbol_from_bound_symbols(self):
        # w.size(1) is b.size(1) + x.size(1). Lowering the conv specializes it
        # to 7, so b.size(1) is replaced with 7 - x.size(1). x.size(1) must be
        # solved from the bound b.size(1), not from itself.
        class Model(torch.nn.Module):
            def forward(self, b, w, x):
                x = torch.cat([x, b], dim=1)
                return torch.nn.functional.conv2d(x, w, stride=2, padding=1)

        def make_inputs(b_channels, x_channels):
            return (
                torch.randn(3, b_channels, 5, 3, device=self.device),
                torch.randn(1, b_channels + x_channels, 2, 2, device=self.device),
                torch.randn(3, x_channels, 5, 3, device=self.device),
            )

        model = Model()
        example_inputs = make_inputs(4, 3)
        dynamic_shapes = tuple((Dim.AUTO,) * t.dim() for t in example_inputs)
        # The default guards, not deferred runtime asserts, create the replacement.
        ep = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_shapes)
        package_path = torch._inductor.aoti_compile_and_package(ep)
        compiled = torch._inductor.aoti_load_package(package_path)
        for inputs in (example_inputs, make_inputs(5, 2)):
            self.assertEqual(compiled(*inputs), model(*inputs))

    @common_utils.parametrize("mark_unbacked", (True, False))
    def test_unbacked_equals_input_size_runtime_assertion(self, mark_unbacked: bool):
        # This test checks the unbacked symint runtime assertions, for the following cases:
        # (A) an unbacked symint equals an unbacked symint (mark_unbacked=True)
        # (B) an unbacked symint equals a backed symint    (mark_unbacked=False)
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                nz = torch.nonzero(a)
                ones = a.new_ones([nz.size(0), b.size(0)])
                torch._check(ones.size(0) >= 1)
                equals = torch.add(ones, c)
                return equals

        model = Model()
        example_inputs = (
            torch.ones(64, device=self.device),
            b := torch.randn((32,), device=self.device),
            c := torch.randn((64, 32), device=self.device),
        )
        if mark_unbacked:
            torch._dynamo.decorators.mark_unbacked(c, 0)
        else:
            torch._dynamo.mark_dynamic(c, 0)

        # Check the runtime assertion is codegen'ed.
        so_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.legacy_compile, model, example_inputs
        )
        lowerbound_check = "u1 >= 1" if mark_unbacked else "u0 >= 2"
        FileCheck().check_count(lowerbound_check, 1).run(code)

        compiled = AOTIRunnerUtil.legacy_load(self.device, so_path)
        compiled(*example_inputs)

        # Check the runtime assertion.
        with self.assertRaisesRegex(Exception, ""):
            unexpected_inputs = (torch.ones(0, device=self.device), b, c)
            compiled(*unexpected_inputs)

        # Try it again without runtime assertions.
        with config.patch({"scalar_asserts": False}):
            AOTIRunnerUtil.run_multiple(model, [example_inputs, unexpected_inputs])

    def test_scalar_range_asserts_disabled_drops_inferred_bound(self):
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                nz = torch.nonzero(a)
                ones = a.new_ones([nz.size(0), b.size(0)])
                return torch.add(ones, c)

        model = Model()
        nonzero_input = torch.ones(64, device=self.device)
        width = torch.randn((32,), device=self.device)
        backed_dim_input = torch.randn((64, 32), device=self.device)
        # 0/1 specialization floors this dim at 2, and u0 is tied to it.
        torch._dynamo.mark_dynamic(backed_dim_input, 0)
        example_inputs = (nonzero_input, width, backed_dim_input)
        INFERRED_BOUND = "u0 >= 2"

        _, code = run_and_get_cpp_code(
            AOTIRunnerUtil.legacy_compile, model, example_inputs
        )
        FileCheck().check(INFERRED_BOUND).run(code)

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_not(INFERRED_BOUND).run(code)

    def test_scalar_range_asserts_disabled_keeps_equality_asserts(self):
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                nz = torch.nonzero(a)
                ones = a.new_ones([nz.size(0), b.size(0)])
                return torch.add(ones, c)

        model = Model()
        nonzero_input = torch.ones(8, device=self.device)
        width = torch.randn((32,), device=self.device)
        backed_dim_input = torch.randn((8, 32), device=self.device)
        torch._dynamo.mark_dynamic(backed_dim_input, 0)
        example_inputs = (nonzero_input, width, backed_dim_input)
        EQUALITY_ASSERT = "Eq(u0, s"

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            so_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )

        FileCheck().check(EQUALITY_ASSERT).run(code)

        compiled = AOTIRunnerUtil.legacy_load(self.device, so_path)
        compiled(*example_inputs)

    def test_scalar_range_asserts_disabled_drops_user_check(self):
        # Input must be dynamic. Against a static one the inferred range
        # already implies u0 < 10 and ShapeEnv folds the check away.
        class Model(torch.nn.Module):
            def forward(self, a):
                nz = torch.nonzero(a)
                unbacked = nz.size(0)
                torch._check(unbacked < 10)
                return a.new_ones([unbacked])

        model = Model()
        nonzero_input = torch.ones(8, device=self.device)
        torch._dynamo.mark_dynamic(nonzero_input, 0)
        example_inputs = (nonzero_input,)
        USER_CHECK = "u0 < 10"

        _, code = run_and_get_cpp_code(
            AOTIRunnerUtil.legacy_compile, model, example_inputs
        )
        FileCheck().check(USER_CHECK).run(code)

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            so_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_not(USER_CHECK).run(code)

        # The point of the flag: 16 nonzeros exceeds the dropped bound, and runs.
        compiled = AOTIRunnerUtil.legacy_load(self.device, so_path)
        over_the_bound = torch.ones(16, device=self.device)
        self.assertEqual(compiled(over_the_bound).shape, torch.Size([16]))

    def test_scalar_range_asserts_disabled_keeps_two_sided_inequality(self):
        # Relates two data-dependent sizes, so ShapeEnv cannot fold it into
        # var_to_range and it survives as its own assert.
        class Model(torch.nn.Module):
            def forward(self, a, b):
                shorter = torch.nonzero(a).size(0)
                longer = torch.nonzero(b).size(0)
                torch._check(shorter <= longer)
                return a.new_ones([shorter]), b.new_ones([longer])

        model = Model()
        example_inputs = (
            torch.ones(4, device=self.device),
            torch.ones(8, device=self.device),
        )
        TWO_SIDED = "Expected u0 <= u1"

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check(TWO_SIDED).run(code)

    def test_scalar_range_asserts_disabled_keeps_unbacked_vs_backed_bound(self):
        # Bounded by a dim the caller declared, so a contract, not a sample.
        class Model(torch.nn.Module):
            def forward(self, a, b):
                count = torch.nonzero(a).size(0)
                torch._check(count <= b.size(0))
                return b.new_ones([count])

        model = Model()
        nonzero_input = torch.ones(4, device=self.device)
        backed_dim_input = torch.randn((8, 2), device=self.device)
        torch._dynamo.mark_dynamic(backed_dim_input, 0)
        example_inputs = (nonzero_input, backed_dim_input)
        MIXED_BOUND = r"Expected u\d+ <= s\d+"

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_regex(MIXED_BOUND).run(code)

    def test_scalar_range_asserts_disabled_keeps_sum_equality(self):
        # The jagged total-length contract -- highest-value assert we keep.
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                total = torch.cat([a, b]).size(0)
                count = torch.nonzero(c).size(0)
                torch._check(count == total)
                return c.new_ones([count])

        model = Model()
        first = torch.randn(4, device=self.device)
        second = torch.randn(4, device=self.device)
        torch._dynamo.mark_dynamic(first, 0)
        torch._dynamo.mark_dynamic(second, 0)
        example_inputs = (first, second, torch.ones(8, device=self.device))
        SUM_EQUALITY = r"Expected Eq\(u\d+, s\d+ \+ s\d+\)"

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_regex(SUM_EQUALITY).run(code)

    @patch.dict(os.environ, {"TORCHINDUCTOR_SCALAR_ASSERTS_FULL": "1"})
    def test_scalar_range_asserts_disabled_under_full_runtime_assert(self):
        # Here asserts arrive as lowered aten._assert_scalar args rather than
        # from var_to_range. It is a JK rollout in fbcode, so flipping it must
        # not silently un-drop these bounds.
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                nz = torch.nonzero(a)
                ones = a.new_ones([nz.size(0), b.size(0)])
                return torch.add(ones, c)

        model = Model()
        nonzero_input = torch.ones(64, device=self.device)
        width = torch.randn((32,), device=self.device)
        backed_dim_input = torch.randn((64, 32), device=self.device)
        torch._dynamo.mark_dynamic(backed_dim_input, 0)
        example_inputs = (nonzero_input, width, backed_dim_input)
        INFERRED_BOUND = "u0 >= 2"

        _, code = run_and_get_cpp_code(
            AOTIRunnerUtil.legacy_compile, model, example_inputs
        )
        FileCheck().check(INFERRED_BOUND).run(code)

        with config.patch({"unsafe_skip_scalar_range_asserts": True}):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_not(INFERRED_BOUND).run(code)

    def test_unbacked_relation_assert_lite_mode(self):
        # Lite mode retraces the graph (selective_decompose), re-allocating the
        # unbacked symbols the deferred assert is keyed on.
        class Model(torch.nn.Module):
            def forward(self, a, b):
                shorter = torch.nonzero(a).size(0)
                longer = torch.nonzero(b).size(0)
                torch._check(shorter <= longer)
                return a.new_ones([shorter]), b.new_ones([longer])

        def mask(*bits):
            return torch.tensor(bits, dtype=torch.float, device=self.device)

        model = Model()
        example_inputs = (mask(1, 1, 0, 0), mask(1, 1, 1, 0))
        with config.patch(torch._inductor.lite_mode_options):
            so_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile, model, example_inputs
            )
        FileCheck().check_regex(r"Expected u\d+ <= u\d+").run(code)
        compiled = AOTIRunnerUtil.legacy_load(self.device, so_path)
        self.assertEqual(compiled(*example_inputs), model(*example_inputs))
        # Same sizes as the example, so only the relational assert can catch it.
        # Don't match the message: the fbcode runner doesn't surface it.
        with self.assertRaisesRegex(Exception, ""):
            compiled(mask(1, 1, 1, 0), mask(1, 0, 0, 0))

    def test_multi_input_nonzero_slice_shared_dim(self):
        # Regression: when multiple inputs share a dynamic batch dim and are
        # sliced with the same nonzero result, the generated C++ guard code
        # referenced symbolic variables that were replaced during constraint
        # solving but never defined in the wrapper.
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x, a, b, mask):
                n = torch.nonzero(mask).shape[0]
                return self.linear(x[n:]) + a[n:] + b[n:]

        B = Dim("B", min=1, max=1024)
        dynamic_shapes = {
            "x": {0: B},
            "a": {0: B},
            "b": {0: B},
            "mask": {0: B},
        }
        example_inputs = (
            torch.randn(8, 4, device=self.device),
            torch.randn(8, 4, device=self.device),
            torch.randn(8, 4, device=self.device),
            torch.tensor(
                [True, True, False, True, False, False, True, True],
                device=self.device,
            ),
        )
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_none_args_aot_codegen(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 32}, num_stages=5, num_warps=2),
                triton.Config({"BLOCK_SIZE": 64}, num_stages=4, num_warps=4),
            ],
            key=["n_elements"],
        )
        @triton.jit
        def sin_kernel(
            in_ptr0,
            out_ptr,
            # We want to include an arg known to be 1 at compile time
            # This is because we remove None args from the arg list; changing the eq_1/constexpr arg indices.
            # We want to make sure we recompute these correctly
            EQ_1_ARG,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            if in_ptr0 is not None:
                x = tl.load(in_ptr0 + offsets, mask=mask)
            else:
                x = 0.0
            output = tl.sin(x) + EQ_1_ARG
            tl.store(out_ptr + offsets, output, mask=mask)

        def sin_triton(x, out):
            n_elements = out.numel()
            sin_kernel[(n_elements,)](x, out, 1, n_elements)
            return out

        x = torch.randn(65, device=self.device)
        out = torch.empty_like(x)

        not_none_inputs = (x, out)
        none_inputs = (None, out)

        # AOTI compilation specializes on either None or non-None inputs
        # So we have to check twice here

        self.check_model(sin_triton, none_inputs)
        self.check_model(sin_triton, not_none_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @skipIfXpu(
        msg="SYCL work-item index overflow issue when block sizes are used in this test."
    )
    def test_autotune_int64_user_defined_triton_kernel(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.jit
        def add_kernel(
            in_ptr0,
            in_ptr1,
            out_ptr,
            n_elements,
            BLOCK_SIZE: "tl.constexpr",
        ):
            pid0 = tl.program_id(axis=0).to(tl.int64)
            pid1 = tl.program_id(axis=1).to(tl.int64)
            grid0 = tl.num_programs(axis=0).to(tl.int64)
            block_id = pid1 * grid0 + pid0
            block_start = block_id * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements
            x = tl.load(in_ptr0 + offsets, mask=mask)
            y = tl.load(in_ptr1 + offsets, mask=mask)
            s = x.to(tl.int32) + y.to(tl.int32)
            output = (s & 0xFF).to(tl.int8)
            tl.store(out_ptr + offsets, output, mask=mask)

        @torch.library.triton_op("mylib::add", mutates_args=())
        def custom_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                num_blocks = triton.cdiv(n_elements, meta["BLOCK_SIZE"])
                # 2D split to respect the 65535 grid-x limit. Use cdiv-by-constant
                # rather than min(num_blocks, 65535): a symbolic min introduces an
                # inequality guard that AOTInductor dynamic-shape export rejects.
                grid1 = triton.cdiv(num_blocks, 65535)
                grid0 = triton.cdiv(num_blocks, grid1)
                return (grid0, grid1)

            capture_triton(add_kernel)[grid](x, y, output, n_elements, 256)
            return output

        class Model(torch.nn.Module):
            def forward(self, x):
                x = custom_add(x, x)
                split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(
                    x, [512, 512, 512, 512], 1
                )
                getitem_29 = split_with_sizes_1[0]
                return getitem_29 * 3

        n = 1379584

        try:
            buf196 = torch.randint(
                0, 100, (n, 2048), dtype=torch.int8, device=self.device
            )
            example_inputs = (buf196,)

            self.check_model(
                Model(),
                example_inputs,
                dynamic_shapes={
                    "x": (Dim("x", max=1379584), Dim.STATIC),
                },
                options={"max_autotune": True},
            )
        except torch.OutOfMemoryError:
            # CI can OOM because this test uses too much memory
            raise unittest.SkipTest("OOM. Test is too large") from None

    @skipIfMsvcCl(
        "OpenMP crashed application on windows"
    )  # TODO: (xuhancn) need to root cause and fix.
    def test_issue_140766(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.Sequential(
                    torch.nn.Linear(128, 512),
                    torch.nn.ReLU(),
                    torch.nn.Linear(512, 128),
                )
                self.norm = torch.nn.LayerNorm(128)
                self.attn = torch.nn.functional.scaled_dot_product_attention

            def forward(self, x):
                # [2, 128, 4096]
                x = x.transpose(1, 2)
                # [2, 4096, 128]
                for _ in range(2):
                    x = self.forward_block(x)
                return x

            def forward_block(self, x):
                # x: B, H*W, C
                B = x.shape[0]
                H, W, C = 64, 64, 128
                shortcut = x
                x = self.norm(x)
                x = x.reshape(B, H, W, C)
                # B, H, W, C
                x = self.attn(x, x, x)
                x = x.reshape(B, H // 8, W // 8, 8, 8, -1)
                x = x.transpose(2, 3).reshape(B, H * W, -1)

                x = shortcut + x
                x = x + self.mlp(self.norm(x))
                return x

        bs = torch.export.Dim("bs", max=12)
        example_inputs = (torch.randn(2, 128, 4096, device=self.device),)
        self.check_model(Model(), example_inputs, dynamic_shapes={"x": {0: bs}})

    @skip_if_device(
        lambda device: device not in ["cuda", "xpu"],
        "This test is only for CUDA or XPU",
    )
    @requires_gpu
    def test_d2h_copy(self):
        # device to copy host should always have the same stride
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("This test is only for CUDA or XPU")

        class ToCpuModel(nn.Module):
            def forward(self, x):
                predictions = x.permute(1, 0)
                predictions = torch.nan_to_num(
                    predictions, nan=0.0, posinf=0.0, neginf=0.0
                )
                predictions = predictions.to("cpu", non_blocking=True)
                p = predictions[0]
                ones = p.new_ones(1)
                return p, ones

        model = ToCpuModel().to(GPU_TYPE)
        input_tensor = torch.randn(5, 10, device=GPU_TYPE).to(dtype=torch.float16)
        ep = torch.export.export(model, (input_tensor,))
        package_path = torch._inductor.aoti_compile_and_package(ep)

        aoti_model = torch._inductor.aoti_load_package(package_path)

        expect_res = model(input_tensor)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                getattr(torch.profiler.ProfilerActivity, GPU_TYPE.upper()),
            ],
        ) as prof:
            true_res = aoti_model(input_tensor)

        self.assertEqual(expect_res, true_res)
        all_ops = [event.key for event in prof.key_averages()]
        self.assertTrue(not any("aten::contiguous" in op for op in all_ops))

    @skip_if_device(
        lambda device: device != GPU_TYPE or GPU_TYPE not in ["cuda", "xpu"],
        "This test requires CUDA or XPU",
    )
    @requires_multigpu()
    def test_cuda_to_cuda_device_copy(self):
        if self.device != GPU_TYPE or GPU_TYPE not in ["cuda", "xpu"]:
            raise unittest.SkipTest("This test requires CUDA or XPU")

        device0 = torch.device(type=GPU_TYPE, index=0)
        device1 = torch.device(type=GPU_TYPE, index=1)

        class Model(torch.nn.Module):
            def forward(self, x):
                return x, x.to(device1)

        model = Model().to(device0)
        x = torch.randn(10, device=device0)
        package_path = AOTIRunnerUtil.compile(model, (x,))
        aoti_model = torch._inductor.aoti_load_package(package_path, device_index=0)

        expected = model(x)
        actual = aoti_model(x)

        self.assertEqual(actual[0].device, device0)
        self.assertEqual(actual[1].device, device1)
        self.assertEqual(actual, expected)

    def test_so_without_weight(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 128, 2048, 4096
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with (
            torch.no_grad(),
            config.patch(
                {
                    "always_keep_tensor_constants": True,
                    "aot_inductor.package_constants_in_so": True,
                }
            ),
        ):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        with (
            torch.no_grad(),
            config.patch(
                {
                    "always_keep_tensor_constants": True,
                    "aot_inductor.package_constants_in_so": False,
                }
            ),
        ):
            so_path_weightless = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )
        self.assertTrue(os.path.getsize(so_path) > 10_000_000)
        self.assertTrue(os.path.getsize(so_path_weightless) < 10_000_000)

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path_weightless)

        # Let's check whether the model has correct constant name mapping.
        expected_original_fqns = {
            "L__self___weight": "L__self___weight",
            "L__self___bias": "L__self___bias",
        }
        self.assertEqual(
            expected_original_fqns, runner.get_constant_names_to_original_fqns()
        )

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        attach_weights = {
            "L__self___weight": model.weight,
            "L__self___bias": model.bias,
        }
        runner.update_constant_buffer(attach_weights, False, False)
        expected = model(test_inputs)
        output = runner_call(test_inputs)

        atol, rtol = 3e-4, 3e-4
        self.assertEqual(expected, output, atol=atol, rtol=rtol)

    @parametrize(
        "package_format",
        ["in_so", "binary_blob"],
    )
    def test_package_constants_serialization(self, package_format):
        # Exercises the packaged constant serialization path with a mix of
        # dtypes, odd shapes, and an empty buffer so alignment padding and
        # the numel==0 branch are actually stressed. Covers both packaging
        # formats since they share the same serialization code.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                # Odd dims produce fp32 sizes that aren't multiples of
                # ALIGN_BYTES=64 (e.g. 7*13*4=364 bytes).
                self.fc1 = torch.nn.Linear(7, 13, device=device)
                self.fc2 = torch.nn.Linear(13, 17, device=device)
                self.fc3 = torch.nn.Linear(17, 23, device=device)
                # bf16 scale: 23 * 2 = 46 bytes.
                self.register_buffer(
                    "bf16_scale",
                    torch.randn(23, dtype=torch.bfloat16, device=device),
                )
                # int8 offset: 23 bytes.
                self.register_buffer(
                    "i8_offset",
                    torch.arange(-11, 12, dtype=torch.int8, device=device),
                )
                # numel==0 buffer exercises the size-zero skip path.
                self.register_buffer(
                    "empty", torch.empty(0, dtype=torch.float32, device=device)
                )

            def forward(self, x):
                x = self.fc1(x)
                x = self.fc2(x)
                x = self.fc3(x)
                x = x * self.bf16_scale.to(x.dtype)
                x = x + self.i8_offset.to(x.dtype)
                return x + self.empty.sum()

        example_inputs = (torch.randn(4, 7, device=self.device),)
        patches = {"always_keep_tensor_constants": True}
        if package_format == "in_so":
            patches["aot_inductor.package_constants_in_so"] = True
        else:
            patches["aot_inductor.package_constants_on_disk_format"] = "binary_blob"
        with config.patch(patches):
            self.check_model(Model(self.device), example_inputs, atol=3e-4, rtol=3e-4)

    def test_weight_on_disk_legacy(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 128, 2048, 4096
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)

        with (
            torch.no_grad(),
            config.patch(
                {
                    "always_keep_tensor_constants": True,
                    "aot_inductor.package_constants_in_so": False,
                    "aot_inductor.package_constants_on_disk_format": "pickle_weights",
                    "aot_inductor.package": True,
                }
            ),
        ):
            aoti_files = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        with WritableTempFile(suffix=".pt2") as f:
            package_path = package_aoti(
                f.name,
                {"model": aoti_files},
            )
            pt2_contents = load_pt2(package_path, load_weights_from_disk=True)
            loaded1 = pt2_contents.aoti_runners["model"]

        atol, rtol = 3e-4, 3e-4
        self.assertEqual(loaded1(a), model(a), atol=atol, rtol=rtol)

    def test_extract_constants_map(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        original_weights = {
            "L__self___weight": model.weight,
            "L__self___bias": model.bias,
        }
        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }

        # Extract weights with use_inactive = False, this should be the current weight.
        extracted_original_weights = runner.extract_constants_map(False)
        self.assertEqual(original_weights, extracted_original_weights)

        # update the inactive weights with new_weights, extract inactive weights.
        runner.update_constant_buffer(new_weights, True, False)
        extracted_new_weights = runner.extract_constants_map(True)
        self.assertEqual(new_weights, extracted_new_weights)

        # Swap constant buffer, this should give us the opposite weights.
        runner.swap_constant_buffer()

        extracted_inactive_weights = runner.extract_constants_map(True)
        extracted_active_weights = runner.extract_constants_map(False)
        self.assertEqual(original_weights, extracted_inactive_weights)
        self.assertEqual(new_weights, extracted_active_weights)

    def test_update_constant_buffer(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        # Attribute naming has changed in the new export API, so still use the legacy API here.
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        # Let's check whether the model has correct constant name mapping.
        expected_original_fqns = {
            "L__self___weight": "L__self___weight",
            "L__self___bias": "L__self___bias",
        }
        self.assertEqual(
            expected_original_fqns, runner.get_constant_names_to_original_fqns()
        )

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        runner.update_constant_buffer(new_weights, False, False)
        new_output = runner_call(test_inputs)
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        self.assertEqual(new_expected, new_output)

    def test_update_constant_buffer_simple(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn((3, 3), device=device)

            def forward(self, a):
                return a + self.weight

        model = Model(self.device)
        a = torch.randn((3, 3), device=self.device)
        example_inputs = (a,)

        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        # Let's check whether the model has correct constant name mapping.
        expected_original_fqns = {
            "L__self___weight": "L__self___weight",
        }
        self.assertEqual(
            expected_original_fqns, runner.get_constant_names_to_original_fqns()
        )

        test_inputs = torch.randn((3, 3), device=self.device)
        new_weight = torch.randn((3, 3), device=self.device)
        model.weight = new_weight
        attach_weights = {"L__self___weight": new_weight}
        runner.update_constant_buffer(attach_weights, False, False, False)
        expected = model(test_inputs)

        def runner_call(*args, **kwargs):
            call_spec = runner.get_call_spec()  # type: ignore[attr-defined]
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = pytree.tree_flatten((args, kwargs))[0]
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)  # type: ignore[attr-defined]
            return pytree.tree_unflatten(flat_outputs, out_spec)

        output = runner_call(test_inputs)
        self.assertEqual(expected, output)

    def test_update_inactive_constant_buffer(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output, atol=1e-3, rtol=1e-3)

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )

        runner.update_constant_buffer(new_weights, True, False)
        output_before_swap = runner_call(test_inputs)
        runner.swap_constant_buffer()
        output_after_swap = runner_call(test_inputs)

        self.assertEqual(expected, output_before_swap)
        self.assertEqual(new_expected, output_after_swap)

    def test_update_constant_buffer_rejects_wrong_dtype(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        self.assertEqual(expected, output, atol=1e-3, rtol=1e-3)

        # Every constant is provided, so the full-update check passes, but the
        # dtype does not match the exported float32 constants.
        bad_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device).half(),
            "L__self___bias": torch.randn(N, device=self.device).half(),
        }
        for args in (
            (bad_weights, True, True),  # inactive buffer
            (bad_weights, False, False),  # active buffer
            (bad_weights, True, False, True),  # user managed
        ):
            with self.assertRaises(RuntimeError):
                runner.update_constant_buffer(*args)

        # The active constants were not touched.
        output = runner_call(test_inputs)
        self.assertEqual(expected, output, atol=1e-3, rtol=1e-3)

        # A correctly typed update still works, and a map that mixes a valid
        # constant with a wrong-dtype one is rejected before anything is
        # copied, whichever of the two the container visits first.
        new_weights = {name: w.float() for name, w in bad_weights.items()}
        runner.update_constant_buffer(new_weights, True, True)
        for valid_name in bad_weights:
            mixed_weights = dict(bad_weights)
            mixed_weights[valid_name] = torch.randn_like(new_weights[valid_name])
            with self.assertRaises(RuntimeError):
                runner.update_constant_buffer(mixed_weights, True, True)

        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        runner.swap_constant_buffer()
        output_after_swap = runner_call(test_inputs)
        self.assertEqual(new_expected, output_after_swap)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_free_inactive_buffer(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def runner_call(*args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(test_inputs)
        # Check the outputs, make sure the model is correct here.
        self.assertEqual(expected, output)

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        runner.update_constant_buffer(new_weights, True, False)

        # Make sure we have swapped buffer
        runner.swap_constant_buffer()
        output_after_swap = runner_call(test_inputs)
        self.assertEqual(new_expected, output_after_swap)

        # Free the secondary buffer
        runner.free_inactive_constant_buffer()

        # Create a new set of weights to refill into the already freed buffer.
        new_weights_1 = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        new_expected_1 = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        runner.update_constant_buffer(new_weights_1, True, False)

        output_after_swap_1 = runner_call(test_inputs)
        self.assertEqual(new_expected_1, output_after_swap_1)

        runner.free_inactive_constant_buffer()

    @skip_if_device(
        lambda device: device not in ("cpu", "cuda"), "requires CPU or CUDA"
    )
    def test_free_inactive_buffer_with_runtime_constant_folding(self):
        if self.device not in ("cpu", "cuda"):
            raise unittest.SkipTest("requires CPU or CUDA")

        # free_inactive_constant_buffer() frees the inactive buffer's blob and
        # its folded constants. From the second cycle on, each update writes
        # into a buffer that was freed.
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(64, 128, device=device))
                self.b = torch.nn.Parameter(torch.randn(64, device=device))

            def forward(self, x):
                return x @ torch.relu(self.w.t()) + self.b

        model = Model(self.device)
        x = torch.randn(8, 128, device=self.device)
        with config.patch(
            {
                "always_keep_tensor_constants": True,
                "aot_inductor.use_runtime_constant_folding": True,
            }
        ):
            so_path = AOTIRunnerUtil.legacy_compile(model, (x,))
        if self.device == "cpu":
            runner = torch._C._aoti.AOTIModelContainerRunnerCpu(so_path, 1)
        else:
            runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
                so_path, 1, self.device
            )
        with torch.no_grad():
            self.assertEqual(runner.run([x])[0], model(x), atol=1e-3, rtol=1e-3)

        params = {fqn: p.detach() for fqn, p in model.named_parameters()}
        names = runner.get_constant_names_to_original_fqns()
        self.assertTrue(
            [name for name in names if name.startswith("_FOLDED_CONST_")],
            msg="Expected runtime-folded constants in generated model",
        )
        for k in range(1, 4):
            new_weights = {
                name: params[fqn] + k for name, fqn in names.items() if fqn in params
            }
            runner.update_constant_buffer(new_weights, True, False)
            # In the last cycle, run() folds the swapped-in buffer.
            if k < 3:
                runner.run_const_fold(True)
            runner.swap_constant_buffer()
            expected = x @ torch.relu((params["w"] + k).t()) + (params["b"] + k)
            self.assertEqual(runner.run([x])[0], expected, atol=1e-3, rtol=1e-3)
            runner.free_inactive_constant_buffer()
            self.assertEqual(runner.run([x])[0], expected, atol=1e-3, rtol=1e-3)

    def test_create_with_external_constants(self):
        # AOTInductorModelContainerCreateWithExternalConstants: a runner
        # built from caller-supplied weights must use those weights at
        # inference time, not the constants baked into the .so.
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        # Caller-allocated weights distinct from the .so-baked ones.
        external_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        external_weight_use_counts = {
            name: tensor._use_count() for name, tensor in external_weights.items()
        }

        if self.device == "cpu":
            normal_runner = torch._C._aoti.AOTIModelContainerRunnerCpu(so_path, 1)
            self.assertTrue(normal_runner.did_call_load_constants())
            del normal_runner
            runner = torch._C._aoti.AOTIModelContainerRunnerCpu(
                so_path, 1, external_weights
            )
        elif self.device == "xpu":
            normal_runner = torch._C._aoti.AOTIModelContainerRunnerXpu(
                so_path, 1, self.device
            )
            self.assertTrue(normal_runner.did_call_load_constants())
            del normal_runner
            runner = torch._C._aoti.AOTIModelContainerRunnerXpu(
                so_path, 1, self.device, "", external_weights
            )
        elif self.device == "mps":
            raise unittest.SkipTest("external-constants ctor not bound on MPS runner")
        else:
            normal_runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
                so_path, 1, self.device
            )
            self.assertTrue(normal_runner.did_call_load_constants())
            del normal_runner
            runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
                so_path, 1, self.device, "", external_weights
            )
        self.assertFalse(runner.did_call_load_constants())
        for name, tensor in external_weights.items():
            self.assertEqual(tensor._use_count(), external_weight_use_counts[name] + 1)

        def runner_call(aoti_runner, *args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = aoti_runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = aoti_runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        # If the runner ignored external_weights and used .so-baked weights,
        # output would equal model(test_inputs) with the original (different)
        # weights, and this assertion would fail. The external constructor also
        # calls the release_* path after disabling blob release, so this checks
        # that no-op release did not drop caller-owned constants.
        expected = torch.nn.functional.linear(
            test_inputs,
            external_weights["L__self___weight"],
            external_weights["L__self___bias"],
        )
        output = runner_call(runner, test_inputs)
        self.assertEqual(expected, output)
        self.assertFalse(runner.did_call_load_constants())

        del runner
        for name, tensor in external_weights.items():
            self.assertEqual(tensor._use_count(), external_weight_use_counts[name])

    @skip_if_device(lambda device: device != "cuda", "requires CUDA")
    def test_run_single_threaded_after_constant_fold(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(8, 16, device=device))
                self.b = torch.nn.Parameter(torch.randn(8, device=device))

            def forward(self, x):
                return x @ torch.relu(self.w.t()) + self.b

        model = Model(self.device)
        x = torch.randn(4, 16, device=self.device)
        with config.patch(
            {
                "always_keep_tensor_constants": True,
                "aot_inductor.use_runtime_constant_folding": True,
            }
        ):
            so_path = AOTIRunnerUtil.legacy_compile(model, (x,))
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
            so_path, 1, self.device, "", True
        )
        params = dict(model.named_parameters())
        new_weights = {
            name: params[fqn].detach() + 1
            for name, fqn in runner.get_constant_names_to_original_fqns().items()
            if fqn in params
        }
        # What AOTInductorModelContainerCreateWithExternalConstants does, and
        # it leaves the only model in flight.
        runner.update_constant_buffer(new_weights, False, False, True)
        runner.run_const_fold(False)
        with torch.no_grad():
            for param in params.values():
                param.add_(1)
        self.assertEqual(runner.run([x])[0], model(x))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (out,) = runner.run([x])
        x.copy_(torch.randn_like(x))
        graph.replay()
        self.assertEqual(out, model(x))

    def test_user_managed_buffer_tensor_handle_lifetime(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(6, 16, device=device)
                self.bias = torch.randn(6, device=device)

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight, self.bias)

        model = Model(self.device)
        example_inputs = (torch.randn(8, 16, device=self.device),)
        with torch.no_grad(), config.patch({"always_keep_tensor_constants": True}):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)
        weights = {
            "L__self___weight": torch.randn(6, 16, device=self.device),
            "L__self___bias": torch.randn(6, device=self.device),
        }
        weight_use_counts = {
            name: tensor._use_count() for name, tensor in weights.items()
        }

        runner.update_constant_buffer(weights, True, True, True)
        for name, tensor in weights.items():
            self.assertEqual(tensor._use_count(), weight_use_counts[name] + 1)

        # Preserve the existing free behavior: non-folded map entries remain.
        runner.free_inactive_constant_buffer()
        for name, tensor in weights.items():
            self.assertEqual(tensor._use_count(), weight_use_counts[name] + 1)

        replacement_weights = {
            "L__self___weight": torch.randn(6, 16, device=self.device),
            "L__self___bias": torch.randn(6, device=self.device),
        }
        replacement_use_counts = {
            name: tensor._use_count() for name, tensor in replacement_weights.items()
        }
        runner.update_constant_buffer(replacement_weights, True, True, True)
        for name, tensor in weights.items():
            self.assertEqual(tensor._use_count(), weight_use_counts[name])
        for name, tensor in replacement_weights.items():
            self.assertEqual(tensor._use_count(), replacement_use_counts[name] + 1)

        del runner
        for name, tensor in replacement_weights.items():
            self.assertEqual(tensor._use_count(), replacement_use_counts[name])

    @skip_if_device(lambda device: device not in ["cuda", "xpu"], "requires CUDA/XPU")
    def test_update_user_managed_buffer(self):
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("requires CUDA/XPU")

        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.randn(n, k, device=device)
                self.bias = torch.randn(n, device=device)

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight, self.bias)

        M, N, K = 1024, 4096, 4096
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)
        # Attribute naming has changed in the new export API, so still use the legacy API here.
        compile_config = {
            "always_keep_tensor_constants": True,
            "aot_inductor.weight_use_caching_allocator": True,
        }

        with torch.no_grad(), config.patch(compile_config):
            so_path = AOTIRunnerUtil.legacy_compile(
                model=model,
                example_inputs=example_inputs,
            )

        runner = AOTIRunnerUtil.legacy_load_runner(self.device, so_path)

        def constant_buffer_memory_used():
            return torch.accelerator.memory_allocated(self.device)

        def runner_call(aoti_runner, *args, **kwargs):
            import torch.fx._pytree as fx_pytree

            call_spec = aoti_runner.get_call_spec()
            in_spec = pytree.treespec_loads(call_spec[0])
            out_spec = pytree.treespec_loads(call_spec[1])
            flat_inputs = fx_pytree.tree_flatten_spec((args, kwargs), in_spec)
            flat_inputs = [x for x in flat_inputs if isinstance(x, torch.Tensor)]
            flat_outputs = aoti_runner.run(flat_inputs)
            return pytree.tree_unflatten(flat_outputs, out_spec)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = runner_call(runner, test_inputs)
        self.assertEqual(expected, output, atol=1e-3, rtol=1e-3)

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        mem_before = constant_buffer_memory_used()
        # Do not use user managed_buffer, should allocate an owned constant buffer.
        runner.update_constant_buffer(new_weights, True, False, False)
        mem_after = constant_buffer_memory_used()
        self.assertGreater(mem_after, mem_before)

        runner.swap_constant_buffer()
        new_output = runner_call(runner, test_inputs)
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        self.assertEqual(new_expected, new_output, atol=1e-3, rtol=1e-3)

        # Inplace substitube tensor, without user managed buffer, result should be different.
        new_weights["L__self___weight"].add_(1)
        new_weights["L__self___bias"].add_(1)

        new_output = runner_call(runner, test_inputs)
        # Same as the previous result
        self.assertEqual(new_expected, new_output, atol=1e-3, rtol=1e-3)
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        # Differ from latest result
        self.assertNotEqual(new_expected, new_output)

        # Clear out all buffers
        runner.free_inactive_constant_buffer()
        runner.swap_constant_buffer()
        runner.free_inactive_constant_buffer()

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }
        retained_weight = new_weights["L__self___weight"]
        retained_weight_use_count = retained_weight._use_count()
        mem_before = constant_buffer_memory_used()
        # Try user managed_buffer, should not allocate an owned constant buffer.
        runner.update_constant_buffer(new_weights, True, False, True)
        self.assertEqual(retained_weight._use_count(), retained_weight_use_count + 1)
        mem_after = constant_buffer_memory_used()
        self.assertEqual(mem_before, mem_after, atol=1e-3, rtol=1e-3)

        runner.swap_constant_buffer()
        new_output = runner_call(runner, test_inputs)
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        self.assertEqual(new_expected, new_output, atol=1e-3, rtol=1e-3)

        # Inplace substitube tensor, with user managed buffer, result should be the same.
        new_weights["L__self___weight"].add_(1)
        new_weights["L__self___bias"].add_(1)

        new_output = runner_call(runner, test_inputs)
        new_expected = torch.nn.functional.linear(
            test_inputs, new_weights["L__self___weight"], new_weights["L__self___bias"]
        )
        self.assertEqual(new_expected, new_output, atol=1e-3, rtol=1e-3)

        new_weights = {
            "L__self___weight": torch.randn(N, K, device=self.device),
            "L__self___bias": torch.randn(N, device=self.device),
        }

        runner.update_constant_buffer(new_weights, True, False, True)
        runner.swap_constant_buffer()
        runner.free_inactive_constant_buffer()
        self.assertEqual(retained_weight._use_count(), retained_weight_use_count + 1)

        model.weight = torch.nn.Parameter(new_weights["L__self___weight"])
        model.bias = torch.nn.Parameter(new_weights["L__self___bias"])

        updated_state_dict = {
            "weight": torch.ones_like(model.weight),
            "bias": torch.zeros_like(model.bias),
        }

        model.load_state_dict(updated_state_dict)

        new_output = runner_call(runner, test_inputs)
        expected_output = model(test_inputs)
        torch.testing.assert_close(new_output, expected_output, atol=1e-3, rtol=1e-3)

        with self.assertRaises(AssertionError):
            torch.testing.assert_close(new_expected, new_output, atol=1e-3, rtol=1e-3)

        del runner
        self.assertEqual(retained_weight._use_count(), retained_weight_use_count)

    @_requires_non_mps_gpu
    def test_load_constants_allow_h2d_copy(self):
        # End-to-end check that AOTICompiledModel.load_constants(allow_h2d_copy=True)
        # accepts a CPU state_dict for a non-CPU model, the way a typical user
        # would after torch.load(..., map_location="cpu").
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(n, k, device=device))

            def forward(self, a):
                return torch.nn.functional.linear(a, self.weight)

        M, N, K = 8, 6, 16
        model = Model(N, K, self.device)
        a = torch.randn(M, K, device=self.device)
        example_inputs = (a,)

        package_path = AOTIRunnerUtil.compile(model, example_inputs)
        compiled = torch._inductor.aoti_load_package(package_path)

        (weight_fqn,) = compiled.get_constant_fqns()
        cpu_state_dict = {weight_fqn: torch.randn(N, K, device="cpu")}
        compiled.load_constants(
            cpu_state_dict, check_full_update=True, allow_h2d_copy=True
        )

        test_inputs = torch.randn(M, K, device=self.device)
        expected = torch.nn.functional.linear(
            test_inputs, cpu_state_dict[weight_fqn].to(self.device)
        )
        self.assertEqual(expected, compiled(test_inputs))

        # Without allow_h2d_copy, the same call must error out.
        with self.assertRaises(RuntimeError):
            compiled.load_constants(cpu_state_dict, check_full_update=True)

        # allow_h2d_copy + user_managed must be rejected up-front.
        with self.assertRaises(RuntimeError):
            compiled.load_constants(
                cpu_state_dict,
                check_full_update=True,
                user_managed=True,
                allow_h2d_copy=True,
            )

    def test_cond_share_predicate(self):
        class Model(torch.nn.Module):
            def forward(self, predicate, x):
                y = torch.cond(
                    predicate,
                    lambda: x + 1,
                    lambda: x + 2,
                )

                z = torch.cond(
                    predicate,
                    lambda: y + 1,
                    lambda: y + 2,
                )
                return (z,)

        example_inputs = (
            torch.tensor([True]).to(self.device),
            torch.tensor([1, 2, 3]).to(self.device),
        )
        self.check_model(Model(), example_inputs)

    def test_cond_predicate_on_cpu(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "is_cache_initialized",
                    torch.tensor([False], dtype=torch.bool, device="cpu"),
                    persistent=False,
                )

            def forward(self, x):
                def true_fn(x):
                    return x + 1.0

                def false_fn(x):
                    return x + 0.0

                out = torch.cond(
                    self.is_cache_initialized, true_fn, false_fn, operands=(x,)
                )
                self.is_cache_initialized.fill_(True)
                return out

        model = Model()
        example_inputs = (torch.tensor([1.0], device=self.device),)
        package_path = AOTIRunnerUtil.compile(model, example_inputs)
        optimized = torch._inductor.aoti_load_package(package_path)

        # First call: predicate is False
        result1 = optimized(*example_inputs)
        self.assertEqual(result1.item(), 1.0)

        # Second call: predicate is now True
        result2 = optimized(*example_inputs)
        self.assertEqual(result2.item(), 2.0)

    @skip_if_device(lambda device: device not in ["cuda", "xpu"], "CUDA/XPU test only")
    @unittest.skipIf(
        IS_FBCODE,
        "To enable after the C shim FC window ends",
    )
    def test_misaligned_input_1(self):
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("CUDA/XPU test only")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sin() + x.cos()

        N = 64 * 64 * 64 + 64
        arg = torch.randn(N, device=self.device)
        example_inputs = (arg,)
        model = Model()
        expected = model(*example_inputs)
        package_path = AOTIRunnerUtil.compile(model, example_inputs)
        optimized = torch._inductor.aoti_load_package(package_path)
        # If the model is compiled with aligned inputs, the generated
        # code will check inputs alignment at runtime
        self.code_check_count(
            model, example_inputs, "aoti_torch_clone_preserve_strides", 1
        )

        misaligned_arg = torch.zeros(N + 1, device=self.device)
        misaligned_arg = misaligned_arg[1:]
        misaligned_arg.copy_(arg)
        actual = optimized(misaligned_arg)
        torch.testing.assert_close(actual, expected)

    @skip_if_device(lambda device: device != GPU_TYPE, "GPU alignment checks only")
    @config.patch({"alignment_asserts_inputs": True, "size_asserts": False})
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "0"})
    def test_input_alignment_asserts_without_runtime_checks(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("GPU alignment checks only")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        # One element avoids a misaligned vector load if the assertion is missing.
        x = torch.randn(1, device=self.device)
        package_path = AOTIRunnerUtil.compile(Model(), (x,))
        optimized = torch._inductor.aoti_load_package(package_path)
        optimized(x)
        misaligned = torch.randn(2, device=self.device)[1:]
        with self.assertRaisesRegex(RuntimeError, "bytes aligned"):
            optimized(misaligned)

    @skip_if_device(lambda device: device != GPU_TYPE, "GPU test only")
    def test_misaligned_input_2(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("GPU test only")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sin() + x.cos()

        N = 64 * 64 * 64 + 64
        arg = torch.randn(N, device=self.device)
        misaligned_arg = torch.zeros(N + 1, device=self.device)
        misaligned_arg = misaligned_arg[1:]
        misaligned_arg.copy_(arg)
        example_inputs = (misaligned_arg,)

        model = Model()
        self.check_model(model, example_inputs)
        # If the model is already compiled with a misaligned input, the
        # generated code should NOT contain an alignment check for that input.
        self.code_check_count(
            model, example_inputs, "aoti_torch_clone_preserve_strides", 0
        )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    def test_autotuning_args_reuse(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                x_out = torch.empty_strided(
                    (x.size()[0], x.size()[1]), (x.size()[1], 1), device=GPU_TYPE
                )
                x_out = torch.permute(x_out, [0, 1])
                add_kernel_autotuned[(4,)](x, x, x_out, 16)

                y_out = torch.empty_strided(
                    (y.size()[0], y.size()[1]), (y.size()[1], 1), device=GPU_TYPE
                )
                y_out = torch.permute(y_out, [0, 1])
                add_kernel_autotuned[(64,)](y, y, y_out, 64)

                sub_kernel_autotuned[(4,)](x, x, x_out, 16)

                return x_out, y_out

        example_inputs = (
            torch.randn(4, 4, device=GPU_TYPE),
            torch.randn(8, 8, device=GPU_TYPE),
        )
        dim0_x = Dim("dim0_x", min=1, max=2048)
        dim0_y = Dim("dim0_y", min=1, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_y}}
        self.check_model(
            Model(),
            example_inputs,
            dynamic_shapes=dynamic_shapes,
            options={"max_autotune": True},
        )

    @unittest.skipIf(IS_FBCODE, "Not runnable in fbcode")
    def test_stft(self):
        N_FFT = 400
        HOP_LENGTH = 160

        class Model(torch.nn.Module):
            def forward(self, x):
                window = torch.hann_window(N_FFT, device=x.device)
                stft = torch.stft(
                    x, N_FFT, HOP_LENGTH, window=window, return_complex=True
                )
                magnitudes = stft[..., :-1].abs() ** 2
                return magnitudes

        model = Model()
        example_inputs = (torch.randn(500, device=self.device),)
        self.check_model(model, example_inputs)

    def test_conv3d(self):
        if self.device != GPU_TYPE or not is_big_gpu():
            raise unittest.SkipTest("requires modern GPU to run max-autotune")

        if not _has_sufficient_memory(self.device, 2**35):
            raise unittest.SkipTest("insufficient memory")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                convert_element_type_1271,
                convert_element_type_1272,
                convert_element_type_1273,
            ):
                return torch.ops.aten.convolution.default(
                    convert_element_type_1271,
                    convert_element_type_1272,
                    convert_element_type_1273,
                    [1, 1],
                    [1, 1],
                    [1, 1],
                    False,
                    [0, 0],
                    1,
                )

        example_inputs = (
            torch.randn(1, 64, 5160, 5160, device=self.device),
            torch.randn(3, 64, 3, 3, device=self.device),
            torch.randn(3, device=self.device),
        )
        dynamic_shapes = {
            "convert_element_type_1271": {
                3: torch.export.Dim.DYNAMIC,
                4: torch.export.Dim.DYNAMIC,
            },
            "convert_element_type_1272": None,
            "convert_element_type_1273": None,
        }
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_conv_backends": "TRITON",
            }
        ):
            self.check_model(
                Model(),
                example_inputs,
                atol=0.1,
                rtol=1e-3,
                dynamic_shapes=dynamic_shapes,
            )

    def test_conv1x1_max_autotune(self):
        # conv1x1_via_mm has no C++ kernel, so the C++ wrapper cannot emit it
        # (#204342). Deterministic mode picks the first extern choice instead
        # of the fastest one, which would select conv1x1_via_mm if offered.
        if self.device != GPU_TYPE or not is_big_gpu():
            raise unittest.SkipTest("requires modern GPU to run max-autotune")

        model = torch.nn.Conv2d(512, 32, kernel_size=1).to(self.device)
        example_inputs = (torch.randn(5, 512, 3, 3, device=self.device),)
        # The Triton conv template follows the cuDNN TF32 setting.
        with (
            torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
            config.patch(
                {
                    "max_autotune": True,
                    "max_autotune_conv_backends": "TRITON",
                    "layout_optimization": False,
                    "deterministic": True,
                }
            ),
        ):
            self.check_model(model, example_inputs)

    def test__int_mm(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                return torch._int_mm(x, y)

        example_inputs = (
            torch.randint(-10, 10, (64, 32), device=self.device, dtype=torch.int8),
            torch.randint(-10, 10, (32, 64), device=self.device, dtype=torch.int8),
        )
        self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    def test_mm_out_dtype(self, input_dtype):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.mm(x, y, out_dtype=torch.float32)

        example_inputs = (
            torch.randn(64, 32, device=self.device, dtype=input_dtype),
            torch.randn(32, 64, device=self.device, dtype=input_dtype),
        )
        self.check_model(Model(), example_inputs)

    @_requires_non_mps_gpu
    @unittest.skipIf(config.triton.native_matmul, "matmul is generated")
    @parametrize("input_dtype", [torch.float16, torch.bfloat16])
    def test_bmm_out_dtype(self, input_dtype):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.bmm(x, y, out_dtype=torch.float32)

        example_inputs = (
            torch.randn(4, 64, 32, device=self.device, dtype=input_dtype),
            torch.randn(4, 32, 64, device=self.device, dtype=input_dtype),
        )
        self.check_model(Model(), example_inputs)
        self.code_check_count(
            Model(), example_inputs, f"aoti_torch_{GPU_TYPE}_bmm_dtype_out(", 1
        )

    @_requires_non_mps_gpu
    @parametrize("m", [32])
    @parametrize("n", [64])
    @parametrize("q_group", [32, 64])
    @parametrize("num_groups", [1, 2])
    def test__weight_int4pack_mm(self, m, n, q_group, num_groups):
        if self.device != GPU_TYPE or self.device == "mps":
            raise unittest.SkipTest("requires GPU")

        if TEST_WITH_ROCM:
            if not (CDNA2OrLater() or RDNA3OrLater()):
                self.skipTest("_int4_mm needs CDNA2 or later, or RDNA3 or later")

        class Model(torch.nn.Module):
            def __init__(self, weight, scale_and_zeros) -> None:
                super().__init__()
                self.weight = weight
                self.scale_and_zeros = scale_and_zeros

            def forward(self, a):
                return torch._weight_int4pack_mm(
                    a, self.weight, q_group, self.scale_and_zeros
                )

        def convert_weight_to_int4pack(b):
            b_int32, b_scales_and_zeros = _group_quantize_tensor(
                b, n_bit=4, q_group_size=q_group
            )
            b_int4pack = torch._convert_weight_to_int4pack(b_int32, innerKTiles=2)
            return b_int4pack, b_scales_and_zeros

        k = q_group * num_groups
        a = torch.rand((m, k), device=self.device, dtype=torch.bfloat16)
        b = torch.rand((k, n), device=self.device, dtype=torch.bfloat16)
        b_int4pack, b_scales_and_zeros_f32 = convert_weight_to_int4pack(b)
        model = Model(b_int4pack, b_scales_and_zeros_f32)
        self.check_model(model, (a,))

    @skip_if_device(lambda device: "xpu" not in device, "requires Intel GPU")
    @parametrize("m", [32])
    @parametrize("n", [64])
    @parametrize("q_group", [32, 64])
    @parametrize("num_groups", [1, 2])
    def test__weight_int4pack_mm_with_scales_and_zeros(self, m, n, q_group, num_groups):
        if "xpu" not in self.device:
            raise unittest.SkipTest("requires Intel GPU")

        if TEST_WITH_ROCM:
            if not (CDNA2OrLater() or RDNA3OrLater()):
                self.skipTest("_int4_mm needs CDNA2 or later, or RDNA3 or later")

        class Model(torch.nn.Module):
            def __init__(self, weight, scale, zeros) -> None:
                super().__init__()
                self.weight = weight
                self.scale = scale
                self.zeros = zeros

            def forward(self, a):
                return torch._weight_int4pack_mm_with_scales_and_zeros(
                    a, self.weight, q_group, self.scale, self.zeros
                )

        def _group_quantize_tensor_xpu(w, n_bit=4, q_group_size=16):
            # w [k, n] = [32, 48]
            if w.dim() != 2:
                raise AssertionError(f"Expected 2D tensor, got {w.dim()}D")
            # w [n, k] = [48, 32]
            w = w.transpose(0, 1).contiguous()
            if q_group_size <= 1:
                raise AssertionError(f"Expected q_group_size > 1, got {q_group_size}")
            if w.shape[-1] % q_group_size != 0:
                raise AssertionError(
                    f"w.shape[-1] ({w.shape[-1]}) must be divisible by q_group_size ({q_group_size})"
                )

            # to_quant: [n * k / group_size, group_size]
            to_quant = w.reshape(-1, q_group_size)
            if torch.isnan(to_quant).sum() != 0:
                raise AssertionError("to_quant contains NaN values")

            max_val = to_quant.amax(dim=1, keepdim=True)
            min_val = to_quant.amin(dim=1, keepdim=True)
            max_int = 2**n_bit - 1
            min_int = 0
            scales = (max_val - min_val).clamp(min=1e-6) / max_int
            if torch.isnan(scales).sum() != 0:
                raise AssertionError("scales contains NaN values")

            zeros = min_int - min_val.div(scales).round()
            zeros = torch.clamp(zeros, min_int, max_int)
            zeros = zeros.to(torch.int8)
            if torch.isnan(zeros).sum() != 0:
                raise AssertionError("zeros contains NaN values")

            out = to_quant.div(scales).add(zeros).round().clamp_(min_int, max_int)
            if torch.isnan(out).sum() != 0:
                raise AssertionError("out contains NaN values")

            # [n, k]
            out = out.to(dtype=torch.int32).reshape(w.shape)
            if out.device != torch.device("cpu"):
                out = (out[::, 1::2] << 4 | out[::, 0::2]).to(torch.uint8)

            # Scales and zeros for the same q-group should be contiguous, so we can
            # load as a 32-bit word
            scales = scales.view(w.shape[0], -1).transpose(0, 1).contiguous()
            zeros = zeros.view(w.shape[0], -1).transpose(0, 1).contiguous()

            return out, scales, zeros

        def convert_weight_to_int4pack(b):
            # b_uint8 [n, k //2]
            b_uint8, scales, zeros = _group_quantize_tensor_xpu(
                b, n_bit=4, q_group_size=q_group
            )
            # b_int4pack [k//8, n]
            b_int4pack = torch._convert_weight_to_int4pack(b_uint8, innerKTiles=2)

            return b_int4pack, scales, zeros

        k = q_group * num_groups
        a = torch.rand((m, k), device=self.device, dtype=torch.bfloat16)
        b = torch.rand((k, n), device=self.device, dtype=torch.bfloat16)
        b_int4pack, b_scales, zeros_int8 = convert_weight_to_int4pack(b)
        model = Model(b_int4pack, b_scales, zeros_int8)
        self.check_model(model, (a,))

    def test_assert_tensor_meta(self):
        class Module(torch.nn.Module):
            def forward(self, x):
                torch.ops.aten._assert_tensor_metadata.default(
                    x,
                    dtype=torch.int32,
                )
                return (x + 1,)

        example_inputs = (torch.tensor(1, dtype=torch.int32),)
        with config.patch(
            {
                "implicit_fallbacks": False,
            }
        ):
            self.check_model(
                Module(),
                example_inputs,
                atol=0.1,
                rtol=1e-3,
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @runOnRocm
    @requires_autotune_at_compile_time
    def test_rocm_triton_autotuning(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y, m):
                _M, K = x.shape
                K, N = y.shape
                M = torch.abs(m)
                out = torch.empty((_M, N), device=x.device, dtype=torch.float32)
                grid = lambda META: (  # noqa: E731
                    triton.cdiv(
                        4096 * 2046, META["BLOCK_SIZE_M"] * META["BLOCK_SIZE_N"]
                    ),
                )
                strange_config_matmul_kernel[grid](
                    x,
                    y,
                    out,
                    M,
                    N,
                    K,
                )
                return out

        x = torch.randn(4096, 1024, device=self.device)
        y = torch.randn(1024, 2048, device=self.device)
        m = torch.tensor([4096], dtype=torch.int32, device=self.device)

        with (
            torch.no_grad(),
            config.patch(
                {
                    "triton.autotune_with_sample_inputs": True,
                    "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                    "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
                }
            ),
        ):
            torch._export.aot_compile(Model(), (x, y, m))

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_autotune_at_compile_time
    def test_triton_autotuning(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x, y, m):
                _M, K = x.shape
                K, N = y.shape
                M = torch.abs(m)
                out = torch.empty((_M, N), device=x.device, dtype=torch.float32)
                grid = lambda META: (  # noqa: E731
                    triton.cdiv(
                        4096 * 2046, META["BLOCK_SIZE_M"] * META["BLOCK_SIZE_N"]
                    ),
                )
                strange_config_matmul_kernel[grid](
                    x,
                    y,
                    out,
                    M,
                    N,
                    K,
                )
                return out

        x = torch.randn(4096, 1024, device=self.device)
        y = torch.randn(1024, 2048, device=self.device)
        m = torch.tensor([4096], dtype=torch.int32, device=self.device)

        with config.patch("triton.autotune_with_sample_inputs", True):
            # Use dynamic grid checking (portable across different configs
            # and Triton versions)
            _, src_code = run_and_get_cpp_code(
                torch._export.aot_compile, Model(), (x, y, m)
            )
            actual_grid, expected_grids = get_triton_grid_info(
                strange_config_matmul_kernel, 4096 * 2046, src_code
            )
            self.assertTrue(
                actual_grid is not None, "Could not find grid_0 in generated code"
            )
            self.assertIn(
                actual_grid,
                expected_grids,
                lambda msg: f"{msg}\ngrid_0={actual_grid} not in expected {expected_grids} from kernel configs",
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_autotune_at_compile_time
    def test_triton_mutated_autotuning(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.jit
        def add_one_kernel(X, Y, N):
            pid = tl.program_id(axis=0)
            block_start = pid
            offsets = block_start + tl.arange(0, 1)

            x = tl.load(X + offsets, mask=offsets < N)
            y = x + 1
            tl.store(Y + offsets, y, mask=offsets < N)

        class Model(torch.nn.Module):
            def forward(self, x, y, m):
                _M, K = x.shape
                K, N = y.shape
                M = torch.empty((1), device=x.device, dtype=torch.int32)
                add_one_kernel[(1,)](m, M, 1)
                out = torch.empty((_M, N), device=x.device, dtype=torch.float32)
                grid = lambda META: (  # noqa: E731
                    triton.cdiv(
                        4096 * 2046, META["BLOCK_SIZE_M"] * META["BLOCK_SIZE_N"]
                    ),
                )
                strange_config_matmul_kernel[grid](
                    x,
                    y,
                    out,
                    M,
                    N,
                    K,
                )
                return out

        x = torch.randn(4096, 1024, device=self.device)
        y = torch.randn(1024, 2048, device=self.device)
        m = torch.tensor([4095], dtype=torch.int32, device=self.device)

        with config.patch("triton.autotune_with_sample_inputs", True):
            # Use dynamic grid checking (portable across different configs
            # and Triton versions)
            _, src_code = run_and_get_cpp_code(
                torch._export.aot_compile, Model(), (x, y, m)
            )
            actual_grid, expected_grids = get_triton_grid_info(
                strange_config_matmul_kernel, 4096 * 2046, src_code
            )
            self.assertTrue(
                actual_grid is not None, "Could not find grid_0 in generated code"
            )
            self.assertIn(
                actual_grid,
                expected_grids,
                lambda msg: f"{msg}\ngrid_0={actual_grid} not in expected {expected_grids} from kernel configs",
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_gpu
    @requires_autotune_at_compile_time
    @common_utils.parametrize("offset", [0, 128])
    def test_triton_mutated_strided_autotuning(self, offset):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x):
                base = torch.empty((64, 256), device=x.device, dtype=x.dtype)
                out = base[:, offset : offset + 128]
                double_strided_kernel[(4, 4)](
                    x,
                    out,
                    x.stride(0),
                    out.stride(0),
                    X_BLOCK_SIZE=32,
                    Y_BLOCK_SIZE=16,
                )
                return out

        x = torch.randn(64, 128, device=self.device)
        original_run = CachingAutotuner.run
        observed_calls = 0

        def check_strides(autotuner, *args, **kwargs):
            """Check the actual autotune tensors before launching the strided kernel."""
            nonlocal observed_calls
            if autotuner.fn.__name__ == double_strided_kernel.__name__:
                observed_calls += 1
                # Random fallback inputs must not satisfy this regression test.
                self.assertEqual(args[0], x)
                self.assertEqual(args[0].stride(0), args[2])
                self.assertEqual(args[1].stride(0), args[3])
            return original_run(autotuner, *args, **kwargs)

        with (
            config.patch("triton.autotune_with_sample_inputs", True),
            patch.object(CachingAutotuner, "run", new=check_strides),
        ):
            self.check_model(Model(), (x,))
        self.assertGreater(observed_calls, 0)

    @skip_if_device(
        lambda device: device != GPU_TYPE or device == "mps", "requires GPU"
    )
    @requires_gpu
    @patch.dict(os.environ, {"TRITON_DEBUG": "1"})
    def test_triton_data_dependent_gather_autotune(self):
        # A user-defined Triton kernel that uses tensor data as indices, with
        # TRITON_DEBUG=1 turning an out-of-range offset into a device assert. On
        # the generated inputs of compile-time autotuning, the stacked counts (more
        # than max_pointwise_cat_inputs) share backing storage and the second
        # cumsum reuses the first scan kernel, so the offsets can go negative.
        # Until compile-time autotuning stops launching the kernel on them, run
        # only with autotuning on the example inputs.
        if config.triton.autotune_at_compile_time is not False:
            raise unittest.SkipTest(
                "compile-time autotuning launches the kernel on generated offsets"
            )

        @triton.jit
        def gather_by_offset_kernel(
            in_ptr,
            offsets_ptr,
            out_ptr,
            n_elems,
            in_numel,
            BLOCK: "tl.constexpr",
        ):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < n_elems
            off = tl.load(offsets_ptr + idx, mask=mask, other=0)
            tl.device_assert((~mask) | ((off >= 0) & (off < in_numel)))
            val = tl.load(in_ptr + off, mask=mask, other=0.0)
            tl.store(out_ptr + idx, val, mask=mask)

        n_groups = 9

        class Model(torch.nn.Module):
            def forward(self, dummy, base, *parts):
                extra = torch.cumsum(dummy, 0)
                counts = torch.stack(
                    [t.new_zeros((), dtype=torch.int64) + t.numel() for t in parts]
                )
                starts = torch.cumsum(counts, 0) - counts
                offsets = (base + extra[:, None] + starts[:, None]).reshape(-1)
                flat = torch.cat(parts)
                out = torch.empty(
                    (offsets.numel(),), dtype=flat.dtype, device=flat.device
                )
                gather_by_offset_kernel[(1,)](
                    flat, offsets, out, offsets.numel(), flat.numel(), BLOCK=32
                )
                return out

        dummy = torch.zeros(n_groups, dtype=torch.int64, device=self.device)
        base_a = torch.zeros((n_groups, 2), dtype=torch.int64, device=self.device)
        base_b = torch.zeros((n_groups, 3), dtype=torch.int64, device=self.device)
        parts_a = tuple(
            torch.randn(3 + (i % 3), device=self.device) for i in range(n_groups)
        )
        parts_b = tuple(
            torch.randn(5 + (i % 4), device=self.device) for i in range(n_groups)
        )
        part_dims = tuple({0: Dim(f"len_{i}", min=2, max=64)} for i in range(n_groups))
        dynamic_shapes = {
            "dummy": None,
            "base": {1: Dim("cols", min=2, max=16)},
            "parts": part_dims,
        }
        with config.patch({"max_autotune": True, "force_disable_caches": True}):
            self.check_model_with_multiple_inputs(
                Model(),
                [(dummy, base_a, *parts_a), (dummy, base_b, *parts_b)],
                dynamic_shapes=dynamic_shapes,
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @patch.dict(os.environ, {"TRITON_DEBUG": "1"})
    @requires_autotune_at_compile_time
    def test_triton_dynamic_launcher_grid(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 32}, num_stages=5, num_warps=2),
                triton.Config({"BLOCK_SIZE": 64}, num_stages=4, num_warps=4),
            ],
            key=["numel"],
        )
        @triton.jit
        def add_one_kernel(X, Y, numel, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            tl.device_assert(block_start < numel)
            offsets = block_start + tl.arange(0, BLOCK_SIZE)

            x = tl.load(X + offsets)
            y = x + 1
            tl.store(Y + offsets, y)

        class Model(torch.nn.Module):
            def forward(self, x, value):
                numel = value.item()
                out = torch.zeros_like(x, dtype=torch.float16)

                grid = lambda META: (  # noqa: E731
                    triton.cdiv(numel, META["BLOCK_SIZE"]),
                )
                add_one_kernel[grid](x, out, numel)

                return out

        example_inputs = (
            torch.randn(1024, device=self.device),
            torch.tensor([1024], dtype=torch.int32, device=self.device),
        )

        with config.patch("triton.autotune_with_sample_inputs", True):
            dim0_x = Dim("dim0_x", min=2, max=8192)
            dynamic_shapes = {"x": {0: dim0_x}, "value": {0: Dim.AUTO}}
            self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @patch.dict(os.environ, {"TRITON_DEBUG": "1"})
    @requires_autotune_at_compile_time
    def test_triton_dynamic_launcher_grid_infer_from_tensor(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK_SIZE": 32}, num_stages=5, num_warps=2),
                triton.Config({"BLOCK_SIZE": 64}, num_stages=4, num_warps=4),
            ],
            key=["numel"],
        )
        @triton.jit
        def add_one_kernel(X, Y, numel, BLOCK_SIZE: "tl.constexpr"):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            tl.device_assert(block_start < numel)

            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            x = tl.load(X + offsets)
            y = x + 1
            tl.store(Y + offsets, y)

        class Model(torch.nn.Module):
            def forward(self, x, dim_D):
                numel = x.shape[1] * dim_D.item()
                x = x.repeat(dim_D, 1)
                out = torch.zeros_like(x, dtype=torch.float16)

                grid = lambda META: (  # noqa: E731
                    triton.cdiv(numel, META["BLOCK_SIZE"]),
                )
                add_one_kernel[grid](x, out, numel)

                return out

        example_inputs = (
            torch.randn(1, 1024, device=self.device),
            torch.tensor([2], dtype=torch.int32, device=self.device),
        )

        with config.patch("triton.autotune_with_sample_inputs", True):
            dim1_x = Dim("dim1_x", min=2, max=8192)
            dynamic_shapes = {"x": {0: Dim.AUTO, 1: dim1_x}, "dim_D": {0: Dim.AUTO}}
            self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    def test_composed_dynamic_size(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        example_inputs = (torch.randn(10, device=self.device),)
        dim = torch.export.Dim("dim_0")
        dim_even = 2 * dim
        dynamic_shapes = {
            "x": {0: dim_even},
        }
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    def test_composed_dynamic_size_integer_symbol_recovery(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.unflatten(0, (-1, 1496)).sum(dim=1)

        model = Model().to(self.device)
        dynamic_shapes = {
            "x": {0: 1496 * Dim("batch", min=1, max=8)},
        }
        compile_inputs = (torch.ones(4 * 1496, 2, device=self.device),)
        package_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile,
            model,
            compile_inputs,
            dynamic_shapes=dynamic_shapes,
        )
        self.assertIn("c10::div_floor_integer", code)
        self.assertNotIn("(1.0/1496.0)", code)

        optimized = torch._inductor.aoti_load_package(package_path)
        for batch in (1, 2, 3, 4, 8):
            inputs = (torch.ones(batch * 1496, 2, device=self.device),)
            self.assertEqual(optimized(*inputs), model(*inputs))

    def test_dynamic_reshape_guard_with_zero_factor(self):
        # https://github.com/pytorch/pytorch/issues/209364
        # The second flatten's guard multiplies a factor that is zero at the
        # sample input. The guard solver used to divide by it and narrow an
        # unrelated symbol's range to exclude its own sample value.
        class Model(torch.nn.Module):
            def forward(self, x, w, w2):
                y = torch.nn.functional.conv3d(x, w, stride=2, padding=1)
                y = torch.nn.functional.conv_transpose3d(y, w2, padding=1)
                y = torch.flatten(y, 3, 4)
                return torch.flatten(y.transpose(1, 2), 2, 3)

        model = Model()
        example_inputs = (
            torch.randn(3, 2, 3, 4, 3, device=self.device),
            torch.randn(1, 2, 2, 3, 3, device=self.device),
            torch.randn(1, 2, 2, 2, 2, device=self.device),
        )
        dynamic_shapes = {"x": [Dim.AUTO] * 5, "w": [Dim.AUTO] * 5, "w2": None}
        # Export directly: AOTIRunnerUtil exports with
        # prefer_deferred_runtime_asserts_over_guards=True, which skips the guard.
        ep = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_shapes)
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            package_path = torch._inductor.aoti_compile_and_package(ep)
        compiled = AOTIRunnerUtil.load_package(package_path)
        self.assertEqual(compiled(*example_inputs), model(*example_inputs))

    def test_boolean_indexing(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, z, x1, z1):
                a = x[y]
                a1 = x1[y]
                b = torch.cat([a, z], dim=1)
                b1 = torch.cat([a1, z1], dim=1)
                return b, b1

        x = torch.randn(3, 5, device=self.device)
        y = torch.tensor([0, 1, 1], dtype=torch.bool, device=self.device)
        z = torch.randn(2, 4, device=self.device)
        x1 = torch.randn(3, 5, device=self.device)
        z1 = torch.randn(2, 4, device=self.device)

        example_inputs = (x, y, z, x1, z1)
        s0 = Dim("s0", min=0, max=10240)
        s1 = Dim("s1", min=0, max=10240)
        s2 = Dim("s2", min=0, max=10240)
        s3 = Dim("s3", min=0, max=10240)
        dynamic_shapes = {
            "x": {0: s0, 1: s1},
            "y": {0: s0},
            "z": {0: s2, 1: s3},
            "x1": {0: s0, 1: s1},
            "z1": {0: s2, 1: s3},
        }
        self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device not in ["cuda", "xpu"], "requires CUDA/XPU")
    def test_sym_expr_indexing(self):
        if self.device not in ["cuda", "xpu"]:
            raise unittest.SkipTest("requires CUDA/XPU")

        class Repro(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(
                self,
                episode_builder_position_encoding_observations_weight,
                add_15,
                add_16,
                add_17,
                add_18,
                add_13,
            ):
                device = add_13.device
                arange_1 = torch.ops.aten.arange.start(
                    180,
                    181,
                    device=device,
                    pin_memory=False,
                )
                add_14 = torch.ops.aten.add.Tensor(arange_1, 198)
                arange_1 = None
                stack_1 = torch.ops.aten.stack.default(
                    [add_13, add_14, add_15, add_16, add_17, add_18]
                )
                add_13 = add_14 = add_15 = add_16 = add_17 = add_18 = None
                select_13 = torch.ops.aten.select.int(stack_1, 0, 0)
                stack_1 = None
                embedding_11 = torch.ops.aten.embedding.default(
                    episode_builder_position_encoding_observations_weight, select_13
                )
                episode_builder_position_encoding_observations_weight = select_13 = None
                return (embedding_11,)

        # Embedding weight: vocab_size x emb_dim
        episode_builder_position_encoding_observations_weight = torch.randn(
            100, 16, device=self.device
        )

        # These six must all be 1-D (shape [1]) and same dtype; use Long for embedding indices
        add_13 = torch.tensor(
            [7], dtype=torch.long, device=self.device
        )  # this one is used as the index
        add_15 = torch.tensor([5], dtype=torch.long, device=self.device)
        add_16 = torch.tensor([6], dtype=torch.long, device=self.device)
        add_17 = torch.tensor([7], dtype=torch.long, device=self.device)
        add_18 = torch.tensor([8], dtype=torch.long, device=self.device)

        # Instantiate and run
        m = Repro().to(self.device)

        example_inputs = (
            episode_builder_position_encoding_observations_weight,
            add_15,
            add_16,
            add_17,
            add_18,
            add_13,
        )
        self.check_model(m, example_inputs)

    @skip_if_device(lambda device: device != "cuda", "requires CUDA")
    def test_with_cudagraphs(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        # define CUDAGraph handling wrapper (only works with kwargs for simplicity)
        def cudagraph(f):
            _graphs = {}

            def f_(**kwargs):
                key = hash(
                    tuple(
                        tuple(kwargs[a].shape)
                        for a in sorted(kwargs.keys())
                        if isinstance(kwargs[a], torch.Tensor)
                    )
                )
                if key in _graphs:
                    wrapped, *_ = _graphs[key]
                    return wrapped(**kwargs)
                g = torch.cuda.CUDAGraph()
                in_tensors = {
                    k: v.clone() if isinstance(v, torch.Tensor) else v
                    for k, v in kwargs.items()
                }
                f(**in_tensors)  # stream warmup
                with torch.cuda.graph(g):
                    out_tensors = f(**in_tensors)

                def wrapped(**kwargs):
                    for key in kwargs:
                        in_tensors[key].copy_(kwargs[key])
                    g.replay()
                    if isinstance(out_tensors, torch.Tensor):
                        return out_tensors.clone()
                    elif isinstance(out_tensors, (list, tuple)):
                        return type(out_tensors)(o.clone() for o in out_tensors)
                    raise ValueError("unsupported output type encountered")

                _graphs[key] = (wrapped, g, in_tensors, out_tensors)
                return wrapped(**kwargs)

            return f_

        # define a simple model
        model = torch.nn.Linear(10, 20).to(device=self.device)

        # export + AOTI
        model_kwargs = {
            "input": torch.randn(3, 10, device=self.device),
        }
        ep = torch.export.export(model, args=(), kwargs=model_kwargs, strict=True)

        optimized = torch._inductor.aoti_load_package(
            torch._inductor.aoti_compile_and_package(
                ep,
                inductor_configs={"max_autotune": True},
            ),
            # NB: this flag avoids a CUDAGraph + AOTI runtime multi-threading conflict
            # "Error: operation not permitted when stream is capturing"
            run_single_threaded=True,
        )

        # enable CUDAGraphs
        optimized = cudagraph(optimized)

        # warmup -> run with CUDAGraphs
        for _ in range(3):
            optimized(**model_kwargs)

        # compare against eager
        self.assertEqual(optimized(**model_kwargs), model(**model_kwargs))

    @xfailIfROCm
    def test_aot_cudagraphs_accepts_capturable_model(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class CpuConstant(torch.nn.Module):
            def forward(self, x):
                # Folded into a CUDA constant at compile time. Larger than
                # the constants Inductor inlines as literals.
                return x + torch.arange(16.0).view(4, 4).to(x.device)

        @torch.compiler.nested_compile_region
        def scale(x):
            return x * 2

        class NestedRegion(torch.nn.Module):
            def forward(self, x):
                return scale(x) + scale(x + 1)

        class UnusedInput(torch.nn.Module):
            def forward(self, x, y):
                return x + 1

        class Attention(torch.nn.Module):
            def forward(self, q):
                # Tagged random for its dropout, which is 0 here.
                return torch.nn.functional.scaled_dot_product_attention(q, q, q)

        class StreamsAttribute(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.streams = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

            def forward(self, x):
                return self.streams[0](x)

        class InBoundsAsStrided(torch.nn.Module):
            def forward(self, x):
                # Within the input's 16 elements, at an explicit offset.
                return x.as_strided((2, 2), (4, 1), 1) * 2

        x = torch.randn(4, 4, device=self.device)
        q = torch.randn(1, 2, 16, 64, device=self.device)
        mlp = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU())
        for model, inputs in (
            (mlp.to(self.device), (x,)),
            (CpuConstant(), (x,)),
            (NestedRegion(), (x,)),
            (UnusedInput(), (x, torch.randn(3, device=self.device))),
            (StreamsAttribute().to(self.device), (x,)),
            (InBoundsAsStrided(), (x,)),
            # Different attention backends.
            (Attention(), (q,)),
            *([(Attention(), (q.bfloat16(),))] if PLATFORM_SUPPORTS_BF16 else []),
        ):
            with self.subTest(type(model).__name__):
                options = {"aot_inductor.cudagraphs": True}
                self.check_model(model, inputs, options=dict(options))
                so_path = AOTIRunnerUtil.legacy_compile(model, inputs, options=options)
                runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
                    so_path, 1, self.device
                )
                launches = []
                for _ in range(3):
                    (out,), launched = run_profiled(
                        lambda: runner.run_with_lazy_cuda_graphs(list(inputs))
                    )
                    self.assertEqual(out, model(*inputs))
                    launches.append(launched)
                # Warm-up, capture, replay.
                self.assertEqual(launches, [False, True, True])

    @runOnRocm
    def test_aot_cudagraphs_rejects_rocm(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        with self.assertRaisesRegex(Exception, "ROCm isn't supported yet"):
            AOTIRunnerUtil.compile(
                torch.nn.Linear(4, 4).to(self.device),
                (torch.randn(2, 4, device=self.device),),
                inductor_configs={"aot_inductor.cudagraphs": True},
            )

    def test_aot_cudagraphs_rejects_non_cuda_model(self):
        if self.device == "cuda":
            raise unittest.SkipTest("requires a non-CUDA device")
        with self.assertRaisesRegex(Exception, "doesn't run on CUDA"):
            AOTIRunnerUtil.compile(
                torch.nn.Linear(4, 4).to(self.device),
                (torch.randn(2, 4, device=self.device),),
                inductor_configs={"aot_inductor.cudagraphs": True},
            )

    @xfailIfROCm
    def test_aot_cudagraphs_rejects_uncapturable_models(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class CpuOp(torch.nn.Module):
            def forward(self, x):
                return (x.cpu() * 2).to(x.device)

        class Item(torch.nn.Module):
            def forward(self, x):
                return x * x.sum().item()

        class MutatesInput(torch.nn.Module):
            def forward(self, x):
                x.add_(1)
                return x * 2

        class Cond(torch.nn.Module):
            def forward(self, x):
                return torch.cond(x.sum() > 0, lambda x: x + 1, lambda x: x - 1, (x,))

        class RecordsAndSyncsEvent(torch.nn.Module):
            def forward(self, x):
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    y = x + 1
                event = s.record_event()
                event.synchronize()
                return y * 2

        class SyncsStream(torch.nn.Module):
            def forward(self, x):
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    y = x + 1
                s.synchronize()
                return y * 2

        class SyncsDevice(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                torch.cuda.synchronize()
                return y * 2

        class Random(torch.nn.Module):
            def forward(self, x):
                return x + torch.rand_like(x)

        class AttentionDropout(torch.nn.Module):
            def forward(self, x):
                q = x.view(1, 1, 4, 4)
                return torch.nn.functional.scaled_dot_product_attention(
                    q, q, q, dropout_p=0.5
                )

        class SideStream(torch.nn.Module):
            def forward(self, x):
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    y = x + 1
                return y * 2

        class Effectful(torch.nn.Module):
            def forward(self, x):
                # Checks for errors with an effectful op.
                return torch.linalg.inv(x)

        class InputAsStrided(torch.nn.Module):
            def forward(self, x):
                # Past the end of a (4, 4) input.
                return x.as_strided((4, 4), (4, 1), 1) * 2

        class ReturnsCpuConstant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Larger than the constants Inductor inlines as literals.
                self.register_buffer("table", torch.arange(16.0))

            def forward(self, x):
                return x * 2, self.table

        class WhileLoop(torch.nn.Module):
            def forward(self, x):
                return torch._higher_order_ops.while_loop(
                    lambda i, x: i < 3,
                    lambda i, x: (i + 1, x * 2),
                    (x.new_zeros(()), x),
                )[1]

        for model, reason, configs in (
            (CpuOp(), "cpu device", {}),
            # AOT mode lowers without graph partitioning, which skips CPU ops.
            (CpuOp(), "cpu device", {"triton.cudagraphs": True}),
            (Item(), "incompatible op", {}),
            (MutatesInput(), r"mutated inputs \(1 instances\)\. Found from", {}),
            (Cond(), "control flow operator: torch.cond", {}),
            (RecordsAndSyncsEvent(), "it uses stream op streams.record_event", {}),
            (SyncsStream(), "it uses stream op streams.synchronize_stream", {}),
            (SyncsDevice(), "it uses stream op streams.synchronize_device", {}),
            (Random(), r"it uses random numbers \(prims.inductor_seeds", {}),
            (AttentionDropout(), "it uses random numbers", {}),
            (SideStream(), "it uses a side stream", {}),
            (Effectful(), "_linalg_check_errors.* has side effects", {}),
            (WhileLoop(), "control flow operator: torch.while_loop", {}),
            (InputAsStrided(), "reads a graph input through as_strided", {}),
            (ReturnsCpuConstant(), "output 1 is on cpu", {}),
        ):
            with (
                self.subTest(type(model).__name__, **configs),
                self.assertRaisesRegex(Exception, f"CUDA graph: .*{reason}"),
            ):
                AOTIRunnerUtil.compile(
                    model,
                    (torch.randn(4, 4, device=self.device),),
                    inductor_configs={"aot_inductor.cudagraphs": True, **configs},
                )

        class MutatesOut(torch.nn.Module):
            def forward(self, x, out):
                torch.add(x, 1, out=out)
                return out * 2

        class UnusedInput(torch.nn.Module):
            def forward(self, x, unused):
                return x.relu()

        x = torch.randn(4, 4, device=self.device)
        # The write-back copy_, out's only user, has no stack trace.
        with self.assertRaisesRegex(
            Exception, r"mutated inputs \(1 instances\)\. Found from"
        ):
            AOTIRunnerUtil.compile(
                MutatesOut(),
                (x, torch.randn(4, 4, device=self.device)),
                inductor_configs={"aot_inductor.cudagraphs": True},
            )

        class ReadsPastSlice(torch.nn.Module):
            def forward(self, x):
                # The slice's storage reaches further than its elements.
                return x.as_strided((4, 8), (8, 1)) * 2

        class ReadsSliceGaps(torch.nn.Module):
            def forward(self, x):
                # As many elements as the slice has, but through its gaps.
                return x.as_strided((2, 8), (8, 1)) * 2

        for model in (ReadsPastSlice(), ReadsSliceGaps()):
            with (
                self.subTest(type(model).__name__),
                self.assertRaisesRegex(
                    Exception, "CUDA graph: .*reads a graph input through as_strided"
                ),
            ):
                AOTIRunnerUtil.compile(
                    model,
                    (torch.randn(4, 8, device=self.device)[:, :4],),
                    inductor_configs={"aot_inductor.cudagraphs": True},
                )
        devices = ["cpu"]
        if torch.cuda.device_count() >= 2:
            devices.append(f"{GPU_TYPE}:1")
        for device in devices:
            msg = f"CUDA graph: input 1 is on {device}"
            with (
                self.subTest("UnusedInput", device=device),
                self.assertRaisesRegex(Exception, msg),
            ):
                AOTIRunnerUtil.compile(
                    UnusedInput(),
                    (x, torch.randn(4, device=device)),
                    inductor_configs={"aot_inductor.cudagraphs": True},
                )

    @xfailIfROCm
    def test_aot_cudagraphs_checks_subgraphs(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        def cpu_op(x):
            return (x.cpu() * 2).to(x.device)

        def item(x):
            return x * x.sum().item()

        for fn, reason in ((cpu_op, "cpu device"), (item, "incompatible op")):
            with (
                self.subTest(fn.__name__),
                torch._dynamo.config.patch(
                    enable_invoke_subgraph_regional_compile=True,
                    inline_single_use_invoke_subgraph=False,
                ),
            ):
                region = torch.compiler.nested_compile_region(fn)

                class Model(torch.nn.Module):
                    def forward(self, x):
                        return region(x) + region(x * 2)

                x = torch.randn(4, 4, device=self.device)
                # The failing op must be inside a subgraph, not inlined.
                graph = torch.export.export(Model(), (x,)).graph
                op = torch.ops.higher_order.invoke_subgraph
                self.assertTrue(graph.find_nodes(op="call_function", target=op))
                with self.assertRaisesRegex(Exception, f"CUDA graph: .*{reason}"):
                    AOTIRunnerUtil.compile(
                        Model(),
                        (x,),
                        inductor_configs={"aot_inductor.cudagraphs": True},
                    )

    @xfailIfROCm
    @requires_multigpu()
    def test_aot_cudagraphs_rejects_multi_device_model(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class Model(torch.nn.Module):
            def forward(self, x):
                return (x.to(f"{GPU_TYPE}:1") * 2).to(x.device)

        with self.assertRaisesRegex(Exception, "CUDA graph: .*multiple devices"):
            AOTIRunnerUtil.compile(
                Model(),
                (torch.randn(4, 4, device=self.device),),
                inductor_configs={"aot_inductor.cudagraphs": True},
            )

    @xfailIfROCm
    def test_aot_cudagraphs_run_captures_and_replays(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU())
        model = model.to(self.device)
        batch = torch.export.Dim("batch", min=1, max=64)
        so_path = AOTIRunnerUtil.legacy_compile(
            model,
            (torch.randn(4, 16, device=self.device),),
            options={"aot_inductor.cudagraphs": True},
            dynamic_shapes=({0: batch},),
        )

        def launches_graph(runner, batch_size):
            x = torch.randn(batch_size, 16, device=self.device)
            (out,), launched = run_profiled(
                lambda: runner.run_with_lazy_cuda_graphs([x])
            )
            self.assertEqual(out, model(x))
            return launched

        def new_runner(env):
            # The container reads the variable when it is created.
            with patch.dict(os.environ, env):
                return torch._C._aoti.AOTIModelContainerRunnerCuda(
                    so_path, 1, self.device
                )

        runner = new_runner({"AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS": "1"})
        # A new shape warms up, is captured on its next call, then replays.
        self.assertEqual(
            [launches_graph(runner, 4) for _ in range(3)], [False, True, True]
        )
        # With the limit reached, another shape runs eagerly.
        self.assertEqual([launches_graph(runner, 8) for _ in range(2)], [False, False])
        self.assertTrue(launches_graph(runner, 4))
        runner = new_runner({"AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS": "3"})
        for batch_size in (4, 8, 16):
            launches = [launches_graph(runner, batch_size) for _ in range(3)]
            self.assertEqual(launches, [False, True, True])
        self.assertEqual([launches_graph(runner, 32) for _ in range(2)], [False, False])
        runner = new_runner({"AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS": "0"})
        self.assertEqual([launches_graph(runner, 4) for _ in range(3)], [False] * 3)
        runner = new_runner({"AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS": "3x"})
        with self.assertRaisesRegex(RuntimeError, "must be a non-negative integer"):
            runner.run_with_lazy_cuda_graphs([torch.randn(4, 16, device=self.device)])

    @xfailIfROCm
    def test_aot_cudagraphs_run_rejects_constant_updates(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU())
        model = model.to(self.device)
        x = torch.randn(4, 16, device=self.device)
        # mmap'd weights, so that the blob reload reaches the container's check
        # instead of failing on the blob size first.
        options = {
            "aot_inductor.cudagraphs": True,
            "aot_inductor.force_mmap_weights": True,
        }
        so_path = AOTIRunnerUtil.legacy_compile(model, (x,), options=options)
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 1, self.device)
        names = runner.get_constant_names_to_original_fqns()

        def new_weights():
            state = model.state_dict()
            weights = {n: torch.randn_like(state[f]) for n, f in names.items()}
            model.load_state_dict({names[n]: w for n, w in weights.items()})
            return weights

        # A warm-up call captures nothing, so the constants can still change.
        runner.run_with_lazy_cuda_graphs([x])
        runner.update_constant_buffer(new_weights(), False, False)
        (out,) = runner.run_with_lazy_cuda_graphs([x])
        self.assertEqual(out, model(x))
        # Now a graph exists.
        msg = "captured CUDA graphs"
        with self.assertRaisesRegex(RuntimeError, msg):
            runner.update_constant_buffer(new_weights(), False, False)
        with tempfile.NamedTemporaryFile() as blob:
            blob.write(bytes(1 << 20))
            blob.flush()
            with self.assertRaisesRegex(RuntimeError, msg):
                runner.update_constant_buffer_from_blob(blob.name)
        with self.assertRaisesRegex(RuntimeError, msg):
            runner.run_const_fold(False)
        # The inactive buffer can still be updated, but not swapped in.
        weights = new_weights()
        runner.update_constant_buffer(weights, True, False)
        with self.assertRaisesRegex(RuntimeError, msg):
            runner.swap_constant_buffer()

    def test_run_on_thread_without_cuda_context(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sin().cos() + 1

        model = Model()
        x = torch.randn(4, 16, device=self.device)
        so_path = AOTIRunnerUtil.legacy_compile(model, (x,))
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 2, self.device)
        # The constant fold at construction gives one instance a completion
        # event without running it, and these runs use the other instance. That
        # leaves the first one available with none of its kernels loaded, so
        # the thread below makes no CUDA runtime call before them.
        for _ in range(2):
            runner.run([x])
            torch.cuda.synchronize()

        result = {}

        def work():
            try:
                (result["out"],) = runner.run([x])
                torch.cuda.synchronize()
            except Exception as e:
                result["error"] = e

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        if "error" in result:
            raise result["error"]
        self.assertEqual(result["out"], model(x))

    @xfailIfROCm
    def test_aot_cudagraphs_run_on_several_instances(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU())
        model = model.to(self.device)
        so_path = AOTIRunnerUtil.legacy_compile(
            model,
            (torch.randn(4, 16, device=self.device),),
            options={"aot_inductor.cudagraphs": True},
        )
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 2, self.device)
        # The binding holds the GIL, so calls take turns: this checks that each
        # instance keeps its own graphs across threads, not overlapping calls,
        # which CudaGraphManagerTest.RunsConcurrently covers.
        errors = []
        barrier = threading.Barrier(4)

        def work():
            try:
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    # Creates the thread's library handles for the eager
                    # reference below before any instance captures.
                    model(torch.randn(4, 16, device=self.device))
                    barrier.wait(timeout=60)
                    for _ in range(20):
                        x = torch.randn(4, 16, device=self.device)
                        (out,) = runner.run_with_lazy_cuda_graphs([x])
                        self.assertEqual(out, model(x))
            except Exception as e:
                errors.append(e)

        def run_threads():
            threads = [threading.Thread(target=work) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        _, launched = run_profiled(run_threads)
        if errors:
            raise errors[0]
        self.assertTrue(launched)

    @xfailIfROCm
    def test_aot_cudagraphs_run_from_package(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU())
        model = model.to(self.device)
        x = torch.randn(4, 16, device=self.device)
        package_path = torch._inductor.aoti_compile_and_package(
            torch.export.export(model, (x,)),
            inductor_configs={"aot_inductor.cudagraphs": True},
        )
        compiled = torch._inductor.aoti_load_package(package_path)
        launches = []
        for _ in range(3):
            out, launched = run_profiled(lambda: compiled.run_with_lazy_cuda_graphs(x))
            self.assertEqual(out, model(x))
            launches.append(launched)
        self.assertEqual(launches, [False, True, True])

    @xfailIfROCm
    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_aot_cudagraphs_run_fails_with_cuda_malloc_async(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Linear(16, 32).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        package_path = torch._inductor.aoti_compile_and_package(
            torch.export.export(model, (x,)),
            inductor_configs={"aot_inductor.cudagraphs": True},
        )
        # The allocator backend is fixed when CUDA initializes.
        code = f"""
import torch
compiled = torch._inductor.aoti_load_package({package_path!r})
x = torch.randn(4, 16, device="cuda")
# A warm-up call, then a capture.
torch.testing.assert_close(compiled.run_with_lazy_cuda_graphs(x), compiled(x))
print("warmed up", flush=True)
compiled.run_with_lazy_cuda_graphs(x)
"""
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("warmed up", proc.stdout)
        self.assertIn("CUDA graph capture isn't supported", proc.stderr)

    @xfailIfROCm
    def test_aot_cudagraphs_run_rejects_unsupported_callers(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Linear(16, 32).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        options = {"aot_inductor.cudagraphs": True}
        so_path = AOTIRunnerUtil.legacy_compile(model, (x,), options=options)
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(
            so_path, 1, self.device, "", True
        )
        with self.assertRaisesRegex(RuntimeError, "run_single_threaded"):
            runner.run_with_lazy_cuda_graphs([x])
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 1, self.device)
        runner.run_with_lazy_cuda_graphs([x])
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            with self.assertRaisesRegex(RuntimeError, "inside a CUDA graph capture"):
                runner.run_with_lazy_cuda_graphs([x])
        # The container still works.
        self.assertEqual(runner.run_with_lazy_cuda_graphs([x])[0], model(x))

    @unittest.skipIf(not IS_LINUX or shutil.which("nm") is None, "needs nm")
    def test_aot_cudagraphs_flag_gates_shim_symbols(self):
        if self.device != "cuda" or TEST_WITH_ROCM:
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Linear(16, 32).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        # Models compiled without the flag must still load on a libtorch that
        # lacks the CUDA graph shim functions.
        symbols = [
            "aoti_torch_create_cuda_graph",
            "aoti_torch_delete_cuda_graph",
            "aoti_torch_create_cuda_mem_pool",
            "aoti_torch_delete_cuda_mem_pool",
            "aoti_torch_cuda_graph_capture_begin",
            "aoti_torch_cuda_graph_capture_end",
            "aoti_torch_cuda_graph_replay",
            "aoti_torch__foreach_copy_",
        ]
        for flag in (False, True):
            so_path = AOTIRunnerUtil.legacy_compile(
                model, (x,), options={"aot_inductor.cudagraphs": flag}
            )
            undefined = subprocess.check_output(["nm", "-uD", so_path], text=True)
            for symbol in symbols:
                self.assertEqual(symbol in undefined, flag, symbol)

    def test_aot_cudagraphs_run_requires_cuda_model(self):
        if self.device != "cpu":
            raise unittest.SkipTest("requires CPU")
        model = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4)
        package_path = torch._inductor.aoti_compile_and_package(
            torch.export.export(model, (x,))
        )
        compiled = torch._inductor.aoti_load_package(package_path)
        with self.assertRaisesRegex(RuntimeError, "requires a CUDA model"):
            compiled.run_with_lazy_cuda_graphs(x)

    def test_aot_cudagraphs_run_requires_flag(self):
        if self.device != "cuda":
            raise unittest.SkipTest("requires CUDA")
        model = torch.nn.Linear(4, 4).to(self.device)
        x = torch.randn(2, 4, device=self.device)
        so_path = AOTIRunnerUtil.legacy_compile(model, (x,))
        runner = torch._C._aoti.AOTIModelContainerRunnerCuda(so_path, 1, self.device)
        with self.assertRaisesRegex(RuntimeError, "aot_inductor.cudagraphs=True"):
            runner.run_with_lazy_cuda_graphs([x])

    def test_custom_op_in_subgraph(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo_add1",
                "(Tensor a) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo_add1", "CompositeExplicitAutograd", lib=lib)
            @torch.library.register_fake("mylib::foo_add1", lib=lib)
            def foo_add1_impl(a: torch.Tensor) -> torch.Tensor:
                return a + 1

            torch.library.define(
                "mylib::foo_add2",
                "(Tensor a) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo_add2", "CompositeExplicitAutograd", lib=lib)
            @torch.library.register_fake("mylib::foo_add2", lib=lib)
            def foo_add2_impl(a: torch.Tensor) -> torch.Tensor:
                return a + 2

            class M(torch.nn.Module):
                def forward(self, x):
                    return torch.cond(
                        x.shape[0] < 5,
                        torch.ops.mylib.foo_add1,
                        torch.ops.mylib.foo_add2,
                        (x,),
                    )

            list_example_inputs = [
                (torch.ones(6, device=self.device),),
                (torch.ones(3, device=self.device),),
            ]
            self.check_model_with_multiple_inputs(
                M(), list_example_inputs, dynamic_shapes=({0: Dim.DYNAMIC},)
            )

    def test_clamp_decomposition(self):
        class Model1(torch.nn.Module):
            def forward(self, x):
                return x.clamp(min=1.5)

        class Model2(torch.nn.Module):
            def forward(self, x):
                return x.clamp(min=2)

        x = torch.randint(4, (4,))

        # the output should have float32 type, not int
        self.check_model(Model1(), (x,))
        # the output should have int type
        self.check_model(Model2(), (x,))

    @unittest.skipIf(not IS_BIG_GPU, "Test requires large GPU memory")
    def test_upper_bound_i64(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        inp = (
            torch.randint(0, 100, (2**18,), device=self.device, dtype=torch.int8),
            torch.tensor([4], device=self.device, dtype=torch.int8),
        )
        ep = torch.export.export(
            Model(),
            inp,
            dynamic_shapes=({0: Dim("d", min=0, max=2**33)}, {0: Dim.STATIC}),
        )
        so_path = torch._inductor.aot_compile(ep.module(), inp)
        m = torch._export.aot_load(so_path, self.device)

        self.assertEqual(Model()(*inp), m(*inp))
        del inp

        inp = (
            torch.randint(0, 100, (3 * 2**30,), device=self.device, dtype=torch.int8),
            torch.tensor([4], device=self.device, dtype=torch.int8),
        )
        # don't check the accuracy of the result to reduce memory usage
        # this test is mostly checking to ensure there's no IMA.
        m(*inp)

    def test_using_model_name_for_files(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model().to(self.device)
        with torch.no_grad():
            package_path: str = AOTIRunnerUtil.compile(
                model,
                example_inputs,
                inductor_configs={
                    "aot_inductor.model_name_for_generated_files": "test_model"
                },
            )

        with zipfile.ZipFile(package_path, "r") as zip_ref:
            all_files = zip_ref.namelist()
            base_dir = "test_model.wrapper/data/aotinductor/model/test_model"
            ext_type = get_module_ext_type()
            self.assertTrue(f"{base_dir}.wrapper.cpp" in all_files)
            self.assertTrue(f"{base_dir}.kernel.cpp" in all_files)
            self.assertTrue(f"{base_dir}.wrapper.{ext_type}" in all_files)

        aot_inductor_module = torch._inductor.aoti_load_package(package_path)
        self.assertEqual(aot_inductor_module(*example_inputs), model(*example_inputs))

    @skip_if_device(
        lambda device: device == "cpu" or device == "mps",
        "only matters for device-to-cpu copy",
    )
    def test_copy_non_blocking_is_pinned(self):
        if self.device == "cpu" or self.device == "mps":
            raise unittest.SkipTest("only matters for device-to-cpu copy")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, b):
                a_cpu = a.to(device="cpu", non_blocking=True)
                b_cpu = b.to(device="cpu", non_blocking=True)
                a_to_cpu_event = torch.Event()
                a_to_cpu_event.record()
                a_to_cpu_event.synchronize()
                return torch.cat([a_cpu, b_cpu])

        model = Model()
        a = torch.randn(2, 2, device=self.device)
        b = torch.randn(2, 2, device=self.device)
        example_inputs = (a, b)
        outputs = model(*example_inputs)
        package_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile, model, example_inputs
        )
        FileCheck().check("pinned").run(code)
        model_aoti = torch._inductor.aoti_load_package(package_path)
        outputs_aoti = model_aoti(*example_inputs)

        self.assertEqual(outputs, outputs_aoti)

    @skip_if_device(lambda device: device != GPU_TYPE, "test is only for GPU_TYPE")
    def test_pad_non_zero_memory_leak(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("test is only for GPU_TYPE")

        class Model(torch.nn.Module):
            def forward(self, x):
                x = x + 1
                x = torch.ops.aten.constant_pad_nd(x, (0, 1, 0, 0), 12345.0)

                return x @ x

        model = Model()
        example_inputs = (torch.randn(2048, 2047, device=self.device),)
        package_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile, model, example_inputs
        )
        outputs = model(*example_inputs)
        model_aoti = torch._inductor.aoti_load_package(package_path)
        outputs_aoti = model_aoti(*example_inputs)

        self.assertEqual(outputs, outputs_aoti, atol=1e-2, rtol=1e-2)

        FileCheck().check_regex(
            r"aoti_torch_as_strided\(buf0_handle, .*, &buf0_handle_restrided\)"
        ).check("wrap_with_raii_handle_if_needed(buf0_handle);").check(
            "RAIIAtenTensorHandle buf0(buf0_handle_restrided);"
        ).run(code)

    @skip_if_device(
        lambda device: device not in ("cuda", "xpu"), "test is only for cuda or xpu"
    )
    @unittest.skipIf(
        IS_FBCODE,
        "different behavior in fbcode",
    )
    def test_codegen_int_array_var_fix_memory_leak(self):
        """
        Fix https://github.com/pytorch/pytorch/issues/167630
        """
        if self.device not in ("cuda", "xpu"):
            raise unittest.SkipTest("test is only for cuda or xpu")

        def make_mlp(in_dim=128, hidden=256, out_dim=64, depth=3):
            layers = []
            d = in_dim
            for _ in range(depth):
                layers += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            layers += [nn.Linear(d, out_dim)]
            return nn.Sequential(*layers)

        batch = 32
        in_dim = 2048
        hidden = 512
        out_dim = 10
        depth = 6

        import gc

        allocated_memory = []
        for _ in range(3):
            torch.accelerator.reset_peak_memory_stats()

            model = make_mlp(in_dim, hidden, out_dim, depth).to(self.device)
            example_inputs = (torch.randn(batch, in_dim, device=self.device),)
            ep = torch.export.export(
                model,
                example_inputs,
            )
            torch._inductor.aoti_compile_and_package(ep)

            del model, example_inputs, ep
            torch.accelerator.synchronize()
            # cuBLAS/hipBLASLt workspaces are cached per handle and stream and
            # counted by memory_allocated(); drop them so only leaks remain.
            if self.device == "cuda":
                torch._C._cuda_clearCublasWorkspaces()
            torch.accelerator.empty_cache()
            gc.collect()
            allocated_memory.append(torch.accelerator.memory_allocated())

        self.assertTrue(allocated_memory[1] == allocated_memory[2])

    @unittest.skipIf(IS_MACOS, "might have no readelf on Mac")
    @unittest.skipIf(IS_WINDOWS, "reads ELF NEEDED entries")
    def test_libtorch_free_so(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )

        model = Model().to(self.device)
        ep = torch.export.export(model, example_inputs)

        package_path = torch._inductor.aoti_compile_and_package(
            ep,
            inductor_configs={
                "aot_inductor.link_libtorch": False,
            },
        )

        torch_libs = {
            "libtorch.so",
            "libc10.so",
            "libtorch_cuda.so",
            "libc10_cuda.so",
            "libtorch_cpu.so",
            "libtorch_xpu.so",
            "libc10_xpu.so",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            # Unpack
            with zipfile.ZipFile(package_path, "r") as zf:
                zf.extractall(tmpdir)

            so_files = list(pathlib.Path(tmpdir).rglob("*.so"))
            self.assertTrue(len(so_files) > 0)

            for so_file in so_files:
                so_copy = pathlib.Path(tmpdir) / f"{so_file.name}.checkcopy"
                so_copy.write_bytes(so_file.read_bytes())

                result = subprocess.run(
                    ["readelf", "-d", str(so_copy)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for line in result.stdout.splitlines():
                    if "NEEDED" in line:
                        for lib in torch_libs:
                            self.assertTrue(lib not in line)

    @unittest.skipUnless(IS_LINUX, "the flag it checks is passed to ELF linkers")
    def test_libtorch_free_so_has_no_unused_openmp_dependency(self):
        # _get_openmp_args adds OpenMP to every Linux link. A model that calls no
        # OpenMP function must still not record libgomp, or the artifact fails to
        # load on a machine without it. A compiler that links as needed by
        # default, such as Ubuntu's GCC, passes this either way, so
        # test_cpp_builder also checks the link command itself.
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        def openmp_libraries(x, options):
            so_path = AOTIRunnerUtil.legacy_compile(
                Model(), (x,), options={"aot_inductor.link_libtorch": False, **options}
            )
            dynamic = subprocess.run(
                ["readelf", "-d", so_path], check=True, capture_output=True, text=True
            ).stdout
            needed = re.findall(r"\(NEEDED\)\s+Shared library: \[(.+?)\]", dynamic)
            self.assertTrue(needed, f"readelf reported no dependencies for {so_path}")
            return [lib for lib in needed if "omp" in lib.lower()]

        # assertFalse names the libraries that came back, assertEqual does not.
        # dynamic_threads would put even this small kernel in a parallel region.
        self.assertFalse(
            openmp_libraries(
                torch.randn(8, device=self.device), {"cpp.dynamic_threads": False}
            )
        )

        # Large enough for Inductor to parallelize the kernel with OpenMP on two
        # threads, so the library is used and has to stay. With
        # fallback_by_default (lite mode) the op goes to ATen and no kernel is
        # generated.
        if self.device == "cpu" and not config.fallback_by_default:
            self.assertTrue(openmp_libraries(torch.randn(4096), {"cpp.threads": 2}))

    def test_unbounded_expr_substitutions(self):
        class Model(torch.nn.Module):
            def forward(self, x, y, a, b):
                u0, s0 = a.item(), b.item()
                u_max = max(u0, 15)
                # construct the equality rule Max(15, u0) == s0 * Max(15, u0)
                torch._check(u_max == s0 * u_max)
                # size x - [Max(u0, 15), 64]
                x = x.expand(u_max, *x.shape).clone()
                return x @ y

        model = Model()

        example_inputs = (
            torch.randn((64,), dtype=torch.bfloat16, device=self.device),
            torch.randn((64, 16), dtype=torch.bfloat16, device=self.device),
            torch.tensor(19, device=self.device),
            torch.tensor(1, device=self.device),
        )
        torch._dynamo.mark_dynamic(example_inputs[-1], 0)

        so_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.legacy_compile, model, example_inputs
        )

        compiled = AOTIRunnerUtil.legacy_load(self.device, so_path)
        compiled_outputs = compiled(*example_inputs)

        eager_outputs = model(*example_inputs)
        torch.testing.assert_close(eager_outputs, compiled_outputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "Mixed-device test requires GPU")
    @requires_gpu
    def test_mixed_device_1(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("Mixed-device test requires GPU")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Buffers are on CPU
                self.register_buffer(
                    "index", torch.tensor([1, 4, 1, 7], device="cpu", dtype=torch.int64)
                )
                self.register_buffer(
                    "src", torch.ones(4, device="cpu", dtype=torch.int64)
                )

            def forward(self, matrix, vector):
                # Inputs are on CUDA
                # 1. Operation on CPU tensors
                z = torch.zeros((vector.shape[0],), device="cpu", dtype=torch.int64)
                scatter_result = z.scatter_add(0, self.index, self.src)

                # 2. Move result to CUDA and continue on CUDA
                v = vector + scatter_result.to(vector.dtype).to(GPU_TYPE)
                return torch.matmul(matrix, v)

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, device=self.device),
        )
        self.check_model(Model(), example_inputs, move_model_to_device=False)

    @skip_if_device(lambda device: device != GPU_TYPE, "Mixed-device test requires GPU")
    @requires_gpu
    def test_mixed_device_constant_view(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("Mixed-device test requires GPU")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cpu_w", torch.arange(64.0).view(32, 2))
                self.register_buffer(
                    "gpu_w", torch.arange(64.0, device=GPU_TYPE).view(32, 2)
                )

            def forward(self, x):
                return (
                    self.cpu_w.t().to(x.device) + x,
                    self.cpu_w[1:].to(x.device),
                    self.gpu_w.t().to("cpu"),
                    self.gpu_w[1:].to("cpu"),
                )

        example_inputs = (torch.randn(2, 32, device=self.device),)
        self.check_model(Model(), example_inputs, move_model_to_device=False)

    @skip_if_device(lambda device: device != GPU_TYPE, "Mixed-device test requires GPU")
    @requires_gpu
    def test_mixed_device_zero_size_constant(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("Mixed-device test requires GPU")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Zero-size CUDA buffer
                self.register_buffer(
                    "empty_buffer",
                    torch.empty(0, device=GPU_TYPE, dtype=torch.float32),
                )
                self.register_buffer(
                    "cpu_indices",
                    torch.tensor([0, 1, 2, 3], device="cpu", dtype=torch.int64),
                )
                self.register_buffer(
                    "cuda_weights",
                    torch.tensor(
                        [1.0, 2.0, 3.0, 4.0], device=GPU_TYPE, dtype=torch.float32
                    ),
                )
                # Another CUDA buffer to verify offset tracking is correct
                self.register_buffer(
                    "cuda_bias",
                    torch.tensor(
                        [0.5, 0.5, 0.5, 0.5], device=GPU_TYPE, dtype=torch.float32
                    ),
                )

            def forward(self, x):
                idx_cuda = self.cpu_indices.to(GPU_TYPE)
                weights = self.cuda_weights[idx_cuda]
                return x * weights + self.cuda_bias

        example_inputs = (torch.randn(4, device=self.device),)
        self.check_model(Model(), example_inputs, move_model_to_device=False)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires GPU")
    @requires_gpu
    @requires_autotune_at_compile_time
    def test_constant_int_kernel_input(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("requires GPU")

        class Model(torch.nn.Module):
            def forward(self, x):
                u0 = x.item()
                device = x.device

                inp = torch.zeros(u0, device=device)
                inp_rand0 = inp + torch.rand(u0, device=device)
                inp_rand1 = inp_rand0 - torch.rand(u0, device=device)
                return torch.where(
                    torch.rand(u0, device=device) > 0.5,
                    inp_rand0 + inp_rand1,
                    inp_rand0 - inp_rand1,
                )

        example_inputs = (torch.tensor(6, dtype=torch.int64, device=self.device),)

        with config.patch("triton.autotune_with_sample_inputs", True):
            AOTIRunnerUtil.run(Model(), example_inputs)

    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_aoti_load_package_in_fresh_subprocess(self):
        """
        Test that loading an AOTI package in a fresh subprocess works correctly.
        This catches initialization bugs that may not appear when loading in the
        same process where the package was compiled.
        """

        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = SimpleModel().to(self.device)
        example_input = (torch.randn(2, 10, device=self.device),)
        exported = torch.export.export(model, example_input)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = pathlib.Path(tmpdir) / "model.pt2"
            torch._inductor.aoti_compile_and_package(
                exported, package_path=str(model_path)
            )

            # Load in a fresh subprocess to reproduce potential bugs
            script = f"""
import torch

torch._inductor.aoti_load_package({str(model_path)!r})
"""
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True
            )
            self.assertEqual(
                result.returncode,
                0,
                lambda msg: f"{msg}\nFailed to load package in subprocess: {result.stdout + result.stderr}",
            )

    @skip_if_device(
        lambda device: device != "cpu", "Only needs one no-Python custom op coverage"
    )
    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_python_custom_op_load_package_error_in_fresh_subprocess(self):
        if self.device != "cpu":
            raise unittest.SkipTest("Only needs one no-Python custom op coverage")

        @torch.library.custom_op("aoti_python_custom_ops::custom_add", mutates_args=())
        def custom_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x + y

        @custom_add.register_fake
        def _(x, y):
            return x + y

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return torch.ops.aoti_python_custom_ops.custom_add(x, y)

        example_inputs = (torch.randn(2, 3), torch.randn(2, 3))
        exported = torch.export.export(Model(), example_inputs)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = pathlib.Path(tmpdir) / "model.pt2"
            torch._inductor.aoti_compile_and_package(
                exported, package_path=str(model_path)
            )

            script = f"""
import torch

torch._inductor.aoti_load_package({str(model_path)!r})
"""
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "Could not find schema for aoti_python_custom_ops::custom_add. "
                "Custom operators created via torch.library.custom_op cannot be run "
                "via AOTI without Python environment. Consider using C++ "
                "TORCH_LIBRARY APIs. See the Custom Operators Landing Page "
                "https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html "
                "for more details.",
                result.stdout + result.stderr,
            )

    @unittest.skip(
        "Skip this test, only for local test. SIGFPE is produced when viewing "
        "empty tensor with dim=0. See D86125095 for model-side workaround."
    )
    def test_view_zero_dim_empty_tensor(self):
        """
        Regression test for viewing an empty tensor with dim=0 in AOTInductor.

        When calling .view(s55, -1, 52) where:
        - The tensor being viewed has size u1 (unbacked symint from .item())
        - s55 is a backed symint from a DIFFERENT tensor's .size(0)
        - s55 can be 0 at runtime

        Previously, the AOTInductor C++ runtime crashed with SIGFPE because:
        - The -1 computation is: (u1*520) / (s55*52)
        - When s55=0, this is division by zero

        Now, we expect a proper RuntimeError to be raised with a meaningful
        error message instead of crashing the process.

        Key pattern from exported_model_graph_aoti.txt line 1182:
        view_90: "bf16[s55, ((10*u1)//s55), 52]" = _broadcast_impl.view(getitem_1, -1, 52)
        - _broadcast_impl has shape [u1, 520] (u1 is unbacked from .item())
        - getitem_1 is s55 (backed from embeddings_1.size(0))
        """

        class Model(torch.nn.Module):
            def forward(self, batch_sizes, embeddings):
                # batch_sizes: i64[s8] - batch size counts per item
                # embeddings: bf16[s55, s12] - embeddings tensor (s55 can be 0)
                # s8 and s55 are INDEPENDENT backed symints

                # Get s55 from embeddings.size(0) - backed symint
                s55 = embeddings.size(0)

                # Get u1 via sum().item() - unbacked symint
                # This mimics: item_1: "Sym(u1)" = sum_2.item()
                u1 = batch_sizes.sum().item()
                torch._check(u1 >= 0)

                # Create values tensor with shape [s8, 520]
                s8 = batch_sizes.size(0)
                values = embeddings.new_zeros(s8, 520)

                # Create data via repeat_interleave - result has shape [u1, 520]
                # This mimics:
                #   idx64: "i64[u1]" = torch.repeat_interleave(arange, batch_sizes, ...)
                #   _broadcast_impl: "bf16[u1, 520]" = cat_2[idx64]
                data = torch.repeat_interleave(values, batch_sizes, dim=0)

                # The problematic view: uses s55 (backed from embeddings, can be 0)
                # but the tensor data has size u1 (unbacked) - DECOUPLED from s55
                # When s55=0: -1 = (u1*520) / (s55*52) = 0/0
                # This mimics line 1182:
                #   view_90 = _broadcast_impl.view(getitem_1, -1, 52)
                result = data.view(s55, -1, 52)

                return result

        # Compile with non-empty tensors
        # At compile time: s8=3, s55=5, u1=5 (sum of batch_sizes = 2+2+1 = 5)
        compile_batch_sizes = torch.tensor(
            [2, 2, 1], dtype=torch.int64, device=self.device
        )
        compile_embeddings = torch.randn(5, 104, device=self.device)
        compile_inputs = (compile_batch_sizes, compile_embeddings)

        # Define dynamic shapes - s55 can be 0 at runtime!
        s8 = Dim("s8", min=1, max=1024)
        s55 = Dim("s55", min=0, max=1024)  # Can be 0!
        s12 = Dim("s12", min=1, max=1024)
        dynamic_shapes = {
            "batch_sizes": {0: s8},
            "embeddings": {0: s55, 1: s12},
        }

        # Export and compile
        model = Model().to(self.device)
        ep = torch.export.export(
            model, compile_inputs, dynamic_shapes=dynamic_shapes, strict=False
        )

        package_path = torch._inductor.aoti_compile_and_package(ep)

        with zipfile.ZipFile(package_path, "r") as z:
            for name in z.namelist():
                if name.endswith("wrapper.cpp"):
                    content = z.read(name).decode("utf-8", errors="replace")
                    # Verify that division and modulo operations are guarded
                    # The new implementation emits AOTI_TORCH_CHECK calls before
                    # computing size expressions that contain division/modulo
                    FileCheck().check("AOTI_TORCH_CHECK(").check("by zero").run(content)

        optimized = torch._inductor.aoti_load_package(package_path)

        # Run with s55=0 (embeddings is empty) and u1=0 (batch_sizes sum to 0)
        # data has shape [0, 520] (u1=0)
        # view(s55=0, -1, 52): -1 = 0*520 / (0*52) = 0/0 = division by zero
        # sum=0, u1=0
        run_batch_sizes = torch.tensor([0], dtype=torch.int64, device=self.device)
        run_embeddings = torch.randn(0, 104, device=self.device)  # s55=0
        run_inputs = (run_batch_sizes, run_embeddings)

        # Should raise RuntimeError instead of crashing with SIGFPE.
        # The generated AOTI_TORCH_CHECK logs the error (including "by zero") to stderr
        # before returning an error code, which is then converted to a RuntimeError.
        # We capture stderr at the file descriptor level to verify the message is logged.
        import tempfile

        # Save original stderr fd and redirect to temp file to capture C++ LOG(ERROR) output
        original_stderr_fd = os.dup(2)
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_stderr:
            temp_stderr_path = temp_stderr.name

        try:
            with open(temp_stderr_path, "w") as new_stderr:
                os.dup2(new_stderr.fileno(), 2)
                try:
                    with self.assertRaises(RuntimeError):
                        optimized(*run_inputs)
                finally:
                    # Flush and restore original stderr
                    new_stderr.flush()
                    os.dup2(original_stderr_fd, 2)
                    os.close(original_stderr_fd)

            # Read captured stderr and verify the "by zero" message was logged
            with open(temp_stderr_path) as f:
                stderr_content = f.read()
            self.assertIn("by zero", stderr_content)
        finally:
            # Clean up temp file
            if os.path.exists(temp_stderr_path):
                os.unlink(temp_stderr_path)

    @skip_if_device(lambda device: device != GPU_TYPE, "combo kernels require GPU")
    def test_combo_kernel_grid_mixed_types(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest("combo kernels require GPU")

        class Model(torch.nn.Module):
            def forward(self, a, b, c, d):
                return a + b, c + d

        # Non-contiguous (transposed) tensors force 2D Triton iteration,
        # creating both x and y range trees in the combo kernel.
        # Dynamic shapes on (a, b) make ynumel_0 dynamic (string in codegen),
        # while static shapes on (c, d) keep ynumel_1 as int.
        # This triggers GridExpr.maximum() with mixed [str, int] in C++ mode,
        # which previously generated std::max(long, int) causing a template
        # deduction error in the AOTInductor C++ wrapper.
        example_inputs = (
            torch.randn(30, 20, device=self.device),
            torch.randn(20, 30, device=self.device).t(),
            torch.randn(40, 30, device=self.device),
            torch.randn(30, 40, device=self.device).t(),
        )
        dim0 = Dim("dim0", min=1, max=100)
        dynamic_shapes = {
            "a": {0: dim0, 1: None},
            "b": {0: dim0, 1: None},
            "c": None,
            "d": None,
        }
        with config.patch({"combo_kernels": True}):
            self.check_model(Model(), example_inputs, dynamic_shapes=dynamic_shapes)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires an accelerator")
    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    def test_bmm_shared_a_numerics(self):
        _skip_unless_bmm_shared_a_runnable(self)
        # Autotuning only times candidates, it does not check them, so a template
        # config that miscompiles can win and silently return garbage. Comparing
        # against eager after a real AOTI compile is what catches that.
        example_inputs = (
            torch.randn(1, 64, 64, device=self.device, dtype=torch.float16),
            torch.randn(128, 64, 32, device=self.device, dtype=torch.float16),
        )
        with config.patch({"max_autotune": True, "bmm_shared_a": True}):
            self.check_model(_bmm_shared_a_model(), example_inputs)

    @skip_if_device(lambda device: device != GPU_TYPE, "requires an accelerator")
    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    def test_bmm_shared_a_offered_when_eligible(self):
        _skip_unless_bmm_shared_a_runnable(self)
        example_inputs = (
            torch.randn(1, 64, 64, device=self.device, dtype=torch.float16),
            torch.randn(128, 64, 32, device=self.device, dtype=torch.float16),
        )
        offered = _record_bmm_shared_a_choices(example_inputs)
        self.assertTrue(offered, "bmm_shared_a was not offered to the autotuner")
        # BLOCK_Q batches share one A tile, so the accumulator is
        # BLOCK_M x BLOCK_N x BLOCK_Q floats; the config space is bounded to keep
        # that in registers.
        for cfg in offered:
            self.assertLessEqual(64, cfg["BLOCK_N"] * cfg["BLOCK_Q"])
            self.assertLessEqual(cfg["BLOCK_N"] * cfg["BLOCK_Q"], 256)
            self.assertLessEqual(
                cfg["BLOCK_M"] * cfg["BLOCK_N"] * cfg["BLOCK_Q"], 64 * 256
            )

    @skip_if_device(lambda device: device != GPU_TYPE, "requires an accelerator")
    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    def test_bmm_shared_a_not_offered_when_disabled(self):
        _skip_unless_bmm_shared_a_runnable(self)
        example_inputs = (
            torch.randn(1, 64, 64, device=self.device, dtype=torch.float16),
            torch.randn(128, 64, 32, device=self.device, dtype=torch.float16),
        )
        offered = _record_bmm_shared_a_choices(example_inputs, bmm_shared_a=False)
        self.assertEqual(offered, [])

    @skip_if_device(lambda device: device != GPU_TYPE, "requires an accelerator")
    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    def test_bmm_shared_a_not_offered_for_small_batch(self):
        _skip_unless_bmm_shared_a_runnable(self)
        # Below the profitability gate: with few batches the grouping only costs
        # parallelism, so the template must decline.
        example_inputs = (
            torch.randn(1, 64, 64, device=self.device, dtype=torch.float16),
            torch.randn(8, 64, 32, device=self.device, dtype=torch.float16),
        )
        offered = _record_bmm_shared_a_choices(example_inputs)
        self.assertEqual(offered, [])

    @skip_if_device(lambda device: device != GPU_TYPE, "requires an accelerator")
    @unittest.skipIf(not IS_BIG_GPU, "requires modern GPU to run max-autotune")
    def test_bmm_shared_a_not_offered_without_broadcast(self):
        _skip_unless_bmm_shared_a_runnable(self)

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.bmm(a, b)

        example_inputs = (
            torch.randn(128, 64, 64, device=self.device, dtype=torch.float16),
            torch.randn(128, 64, 32, device=self.device, dtype=torch.float16),
        )
        offered = _record_bmm_shared_a_choices(example_inputs, model=Model())
        self.assertEqual(offered, [])


class AOTInductorLoggingTest(LoggingTestCase):
    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    @make_logging_test(dynamic=logging.DEBUG)
    def test_shape_env_reuse(self, records):
        # make sure ShapeEnv is only created once and reused afterwards
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + 2

        inputs = (torch.randn(4, 4),)
        dynamic_shapes = {
            "x": {0: Dim.AUTO, 1: Dim.AUTO},
        }
        ep = export(Foo(), inputs, dynamic_shapes=dynamic_shapes, strict=False)
        with torch.no_grad():
            torch._inductor.aot_compile(ep.module(), inputs)
        self.assertEqual([r.msg == "create_env" for r in records].count(True), 1)

    @make_logging_test(dynamic=logging.DEBUG)
    def test_shape_env_reuse_zero_consts_use_consts_asm_false(self, records):
        # make sure ShapeEnv is only created once and reused afterwards
        class Foo(torch.nn.Module):
            def forward(self, x):
                return x + 2

        inputs = (torch.randn(4, 4),)
        dynamic_shapes = {
            "x": {0: Dim.AUTO, 1: Dim.AUTO},
        }
        ep = export(Foo(), inputs, dynamic_shapes=dynamic_shapes, strict=False)
        with (
            torch.no_grad(),
            config.patch({"aot_inductor.use_consts_asm_build": False}),
        ):
            torch._inductor.aot_compile(ep.module(), inputs)
        self.assertEqual([r.msg == "create_env" for r in records].count(True), 1)


class KernelProfileNumelScopeTest(TestCase):
    """Declaration rules for symbolic numels under kernel profiling.

    Profiling wraps each kernel call in its own {} block, so a numel emitted
    inside one is block-scoped and has to be redeclared, while a numel at
    function scope is declared once and assigned thereafter. The wrapper
    method is driven directly because the two rules only diverge when the same
    numel reaches function scope twice, which needs a graph large enough for a
    deduped kernel to be called twice outside a block -- combo kernels suffix
    a numel per sub-kernel and template kernels emit theirs inside a block, so
    no small model produces it.
    """

    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    def _wrapper(self):
        # A fully constructed wrapper over an empty graph. Hand-setting the
        # subset of attributes these paths happen to read today would turn
        # into an AttributeError, and so into a test of nothing, the moment
        # one of them reads a new one.
        fx_graph = torch.fx.Graph()
        fx_graph.output(())
        graph = GraphLowering(
            torch.fx.GraphModule(torch.nn.Module(), fx_graph), cpp_wrapper=True
        )
        with V.set_graph_handler(graph):
            wrapper = CppWrapperCpu()
        # The preamble lands in the header and prefix buffers; `lines` holds
        # the wrapper body, which is what these tests read.
        self.assertEqual(wrapper.lines, [])
        return wrapper

    @staticmethod
    def _numel_arg():
        return SymbolicCallArg(sympy.Symbol("kern_xnumel"), sympy.Integer(64))

    def test_function_scope_numel_is_declared_once(self):
        # The declaration survives to the next use at function scope, so
        # redeclaring it there is a C++ redefinition error.
        #
        # The helper does not read cpp.enable_kernel_profile -- the scope comes
        # from in_profile_scope. Profiling is turned on because that is the
        # configuration the rule has to hold under: it is what makes the
        # kernels emit {} blocks in the first place, and what the version of
        # this helper that redeclared unconditionally keyed on.
        wrapper = self._wrapper()
        arg = self._numel_arg()
        graph = object()
        with config.patch({"cpp.enable_kernel_profile": True}):
            wrapper._generate_symbolic_call_arg_helper(arg, graph)
            wrapper._generate_symbolic_call_arg_helper(arg, graph)
        self.assertEqual(len(wrapper.lines), 2)
        self.assertTrue(wrapper.lines[0].startswith("int64_t kern_xnumel = "))
        self.assertTrue(wrapper.lines[1].startswith("kern_xnumel = "))

    def test_profile_scope_numel_is_redeclared_every_time(self):
        # Each block gets its own declaration, and a block-scoped one is not
        # visible at function scope, so it must not suppress the declaration
        # of a later function-scope use.
        wrapper = self._wrapper()
        arg = self._numel_arg()
        graph = object()
        with config.patch({"cpp.enable_kernel_profile": True}):
            wrapper._generate_symbolic_call_arg_helper(arg, graph, True)
            wrapper._generate_symbolic_call_arg_helper(arg, graph, True)
            wrapper._generate_symbolic_call_arg_helper(arg, graph)
        self.assertEqual(len(wrapper.lines), 3)
        for line in wrapper.lines:
            self.assertTrue(line.startswith("int64_t kern_xnumel = "))

    def test_scope_depth_unwinds_when_the_body_raises(self):
        # The depth decides whether a numel is redeclared, so leaking it past a
        # kernel that failed to emit would mis-scope every numel after it.
        wrapper = self._wrapper()
        with config.patch({"cpp.enable_kernel_profile": True}):
            with self.assertRaises(RuntimeError):
                with wrapper.kernel_profile_scope("kern", []):
                    raise RuntimeError("kernel emission failed")
        self.assertEqual(wrapper.kernel_profile_scope_depth, 0)

    def test_guard_blocks_nest_and_track_their_depth(self):
        # Both halves matter: the braces are what scope the numel in the
        # generated code, and the depth is what the recording side reads to
        # know it is inside them.
        wrapper = self._wrapper()
        with config.patch({"cpp.enable_kernel_profile": True}):
            self.assertEqual(wrapper.kernel_profile_scope_depth, 0)
            with wrapper.kernel_profile_scope("outer", []):
                self.assertEqual(wrapper.kernel_profile_scope_depth, 1)
                with wrapper.kernel_profile_scope("inner", []):
                    self.assertEqual(wrapper.kernel_profile_scope_depth, 2)
        self.assertEqual(wrapper.kernel_profile_scope_depth, 0)
        code = IndentedBuffer()
        for line in wrapper.lines:
            line.codegen(code)
        self.assertEqual(code.getvalue().split(), ["{", "{", "}", "}"])
        # The blocks also bracket the memos a declaration inside one would
        # otherwise leak out of, so an unbalanced push would strand a snapshot.
        self.assertEqual(wrapper.computed_sizes_stack, [])
        self.assertEqual(wrapper._kernel_profile_scope_state, [])

    def test_no_block_is_emitted_when_profiling_is_off(self):
        wrapper = self._wrapper()
        with config.patch({"cpp.enable_kernel_profile": False}):
            with wrapper.kernel_profile_scope("kern", []):
                pass
        self.assertEqual(wrapper.lines, [])
        self.assertEqual(wrapper.kernel_profile_scope_depth, 0)

    def test_no_block_is_emitted_under_memory_planning(self):
        # MemoryPlanner runs instead of memory_plan_reuse and does not treat
        # these braces as a boundary, so a pool created inside one would be
        # declared there and named after it.
        wrapper = self._wrapper()
        with config.patch({"cpp.enable_kernel_profile": True, "memory_planning": True}):
            with wrapper.kernel_profile_scope("kern", []):
                pass
        self.assertEqual(wrapper.lines, [])
        self.assertEqual(wrapper.kernel_profile_scope_depth, 0)


class KernelProfileScopeMemoryPlanningTest(TestCase):
    """A profiling block bounds buffer reuse, not just declarations.

    CppWrapperCpuArrayRef plans its allocations with its own copy of the pass
    rather than the base one, so the block has to be a planning boundary in
    both. A reuse planned across a brace emits `auto new = std::move(old);`
    after the `}` that destroyed `old`.
    """

    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    class _ProbeLine(MemoryPlanningLine):
        """Records which planning state it was planned against."""

        def plan(self, state):
            self.state = state
            return self

    def test_profile_scope_is_a_planning_boundary_under_array_ref(self):
        fx_graph = torch.fx.Graph()
        fx_graph.output(())
        graph = GraphLowering(
            torch.fx.GraphModule(torch.nn.Module(), fx_graph), cpp_wrapper=True
        )
        # memory_plan_reuse reads the lowered outputs to decide which trailing
        # lines are pointless; lowering is what would normally set them.
        graph.graph_outputs = []
        # The wrapper reads allow_stack_allocation in __init__, and it is what
        # selects this wrapper in the first place.
        with (
            config.patch({"aot_inductor.allow_stack_allocation": True}),
            V.set_graph_handler(graph),
        ):
            wrapper = CppWrapperCpuArrayRef()
            outside = self._ProbeLine(wrapper)
            inside = self._ProbeLine(wrapper)
            wrapper.lines = [
                outside,
                EnterKernelProfileScopeLine(wrapper),
                inside,
                ExitKernelProfileScopeLine(wrapper),
            ]
            wrapper.memory_plan_reuse()
        self.assertIsNot(
            inside.state,
            outside.state,
            "buffers freed inside a profiling block were offered to the reuse "
            "pool outside it",
        )


class TestAOTInductorConfig(TestCase):
    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    def test_no_compile_standalone(self):
        with config.patch({"aot_inductor_mode.compile_standalone": False}):
            result = maybe_aoti_standalone_config({})
            self.assertEqual(result, {})

    def test_compile_standalone_sets_package_cpp(self):
        result = maybe_aoti_standalone_config(
            {"aot_inductor_mode.compile_standalone": True}
        )
        self.assertEqual(result["aot_inductor.package_cpp_only"], True)
        self.assertEqual(result["aot_inductor_mode.compile_standalone"], True)
        self.assertEqual(result["aot_inductor.embed_kernel_binary"], True)
        self.assertEqual(
            result["aot_inductor.emit_multi_arch_kernel"], not torch.version.hip
        )
        self.assertEqual(
            result["aot_inductor.model_name_for_generated_files"], "aoti_model"
        )
        self.assertEqual(result["aot_inductor.dynamic_linkage"], False)

    def test_compile_standalone_explicit_set(self):
        patches = {
            "aot_inductor_mode.compile_standalone": True,
            "aot_inductor.package_cpp_only": True,
            "aot_inductor.embed_kernel_binary": True,
            "aot_inductor.dynamic_linkage": False,
            "aot_inductor.link_libtorch": False,
            "aot_inductor.emit_multi_arch_kernel": not torch.version.hip,
            "aot_inductor.model_name_for_generated_files": "aoti_model",
        }
        result = maybe_aoti_standalone_config(patches)
        self.assertEqual(result, patches)

    def test_compile_standalone_package_cpp_false_raises(self):
        patches = {
            "aot_inductor_mode.compile_standalone": True,
            "aot_inductor.package_cpp_only": False,
        }
        with self.assertRaises(RuntimeError):
            maybe_aoti_standalone_config(patches)

        with config.patch({"aot_inductor.package_cpp_only": False}):
            patches = {
                "aot_inductor_mode.compile_standalone": True,
            }
            with self.assertRaises(RuntimeError):
                maybe_aoti_standalone_config(patches)

    def test_compile_standalone_cross_compile_windows_package_format(self):
        patches = {
            "aot_inductor.cross_target_platform": "windows",
            "aot_inductor.package_constants_in_so": True,
        }
        with self.assertRaises(RuntimeError):
            maybe_aoti_standalone_config(patches)


common_utils.instantiate_parametrized_tests(AOTInductorTestsTemplate)


def fail_cpu(is_skip=False):
    return TestFailure(
        ("cpu",),
        is_skip=is_skip,
    )


def fail_mps(is_skip=False):
    return TestFailure(
        ("mps",),
        is_skip=is_skip,
    )


def fail_gpu(suffixes: tuple[str, ...], is_skip=False):
    return TestFailure(
        suffixes,
        is_skip=is_skip,
    )


# test_failures, xfail by default, set is_skip=True to skip
CPU_TEST_FAILURES = {
    # TODO: failed internally
    "test_multiple_output_alias": fail_cpu(is_skip=True),
}

# test_failures, xfail by default, set is_skip=True to skip
GPU_TEST_FAILURES = {
    # quantized unsupported for GPU
    "test_quantized_linear": fail_gpu(("cuda", "xpu")),
    "test_quanatized_int8_linear": fail_gpu(("cuda", "xpu")),
    "test_quantized_int8_linear_lite_mode": fail_gpu(("cuda", "xpu")),
    "test_quantized_linear_bias_none": fail_gpu(("cuda", "xpu")),
    # This test forces lazy dual-wrapper mode; torch.cond support for that
    # mode is covered by AOTInductorTestDualWrapper skips below.
    "test_cond_symint_input_disable_one_pass": fail_gpu(("cuda", "xpu"), is_skip=True),
}

MPS_TEST_FAILURES = {
    # MPS Inductor does not implement frexp.
    "test_structseq_output_op_frexp_strict_False": fail_mps(is_skip=True),
    "test_structseq_output_op_frexp_strict_True": fail_mps(is_skip=True),
    # aten::_scaled_dot_product_efficient_attention is not currently implemented for the MPS device.
    "test_scaled_dot_product_efficient_attention": fail_mps(),
    # MPS doesn't support float64
    "test_while_loop_with_conv_dynamic_True": fail_mps(),
    "test_while_loop_with_conv_dynamic_False": fail_mps(),
    # MPS doesn't support float8
    "test_fp8": fail_mps(),
    "test_fp8_view_of_param": fail_mps(),
    # cannot initialize a parameter of type 'double' with an rvalue of type 'std::nullptr_t'
    "test_fallback_kernel_with_symexpr_output": fail_mps(),
    # correctness issue
    "test_index_put_with_none_index": fail_mps(),
    # Error device may not be nil
    "test_zero_size_weight": fail_mps(is_skip=True),
    # MPSGraph does not support tensor dims > INT_MAX
    "test_upper_bound_i64": fail_mps(is_skip=True),
    # MPS doesn't support triton
    "test_autotuning_args_reuse": fail_mps(),
    "test_triton_autotuning": fail_mps(),
    "test_triton_dynamic_launcher_grid": fail_mps(),
    "test_triton_dynamic_launcher_grid_infer_from_tensor": fail_mps(),
    "test_triton_kernel_on_device_tma_dynamic_False_tma_version_new": fail_mps(),
    "test_triton_kernel_on_device_tma_dynamic_False_tma_version_old": fail_mps(),
    "test_triton_kernel_on_device_tma_dynamic_True_tma_version_new": fail_mps(),
    "test_triton_kernel_on_device_tma_dynamic_True_tma_version_old": fail_mps(),
    "test_size_with_unbacked_add_expr_transitive": fail_mps(),
    "test_size_with_unbacked_add_and_mul_expr": fail_mps(),
    "test_triton_next_power_of_2": fail_mps(),
    "test_sympy_cpp_printer_min_max_minmax0": fail_mps(),
    "test_sympy_cpp_printer_min_max_minmax1": fail_mps(),
    "test_triton_kernel_dynamic_shape_with_div": fail_mps(),
    "test_triton_kernel_reinterpret_view": fail_mps(),
    "test_triton_kernel_tma_descriptor_1d_dynamic_False_tma_version_new_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_1d_dynamic_False_tma_version_old_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_1d_dynamic_True_tma_version_new_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_1d_dynamic_True_tma_version_old_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_2d_dynamic_False_tma_version_new_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_2d_dynamic_False_tma_version_old_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_2d_dynamic_True_tma_version_new_mps": fail_mps(),
    "test_triton_kernel_tma_descriptor_2d_dynamic_True_tma_version_old_mps": fail_mps(),
    "test_triton_kernel_sympy_expr_arg": fail_mps(),
    "test_triton_kernel_sympy_fn_like_arg": fail_mps(),
    "test_triton_kernel_with_none_input": fail_mps(),
    "test_triton_kernel_equal_to_1_arg": fail_mps(),
    "test_triton_kernel_with_none_inputs_and_equal_to_1_arg": fail_mps(),
    "test_triton_kernel_equal_to_1_float_arg_dynamic_True": fail_mps(),
    "test_triton_kernel_equal_to_1_float_arg_dynamic_False": fail_mps(),
    "test_triton_kernel_weird_param_order": fail_mps(),
    "test_triton_kernel_dynamic_grid": fail_mps(),
    "test_repeated_user_defined_triton_kernel_embed_kernel_binary_False": fail_mps(),
    "test_repeated_user_defined_triton_kernel_embed_kernel_binary_True": fail_mps(),
    "test_triton_kernel_extern_kernel_arg": fail_mps(),
    "test_triton_kernel_multi_output_arg": fail_mps(),
    "test_triton_kernel_reinterpret_view_mem_leak": fail_mps(),
    "test_triton_mutated_autotuning": fail_mps(),
    "test_sym_i64_input_codegen": fail_mps(),
    "test_none_args_aot_codegen": fail_mps(),
    "test_aoti_debug_printer_sym_inputs": fail_mps(),
    "test_aoti_debug_printer_user_defined_triton_kernel": fail_mps(),
    "test_autotune_int64_user_defined_triton_kernel": fail_mps(),
}


class AOTInductorTestABICompatibleCpu(TestCase):
    hw_classification = HardwareClassification.CPU

    device = "cpu"
    device_type = "cpu"
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = False
    use_minimal_arrayref_interface = False

    @unittest.skipUnless(IS_WINDOWS, "Windows OpenMP DLL lifetime")
    def test_windows_openmp_runtime_unload(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return (x + 1,)

        size = 65536
        inputs = (torch.randn(size),)
        exported = torch.export.export(Model(), inputs)
        model_path = torch._inductor.aot_compile(
            exported.module(),
            inputs,
            options={"cpp.threads": 2, "cpp.min_chunk_size": 4096},
        )
        source = textwrap.dedent(
            """
            import ctypes, gc, os, shutil, sys, tempfile
            import torch

            model_path, size = sys.argv[1], int(sys.argv[2])
            torch.set_num_threads(2)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p

            results = []
            for index in range(8):
                x = torch.full((size,), float(index))
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "model.dll")
                    shutil.copyfile(model_path, path)
                    assert kernel32.GetModuleHandleW(path) is None
                    runner = torch._C._aoti.AOTIModelContainerRunnerCpu(path, 1)
                    assert kernel32.GetModuleHandleW(path) is not None
                    output = runner.run([x])[0]
                    del runner
                    gc.collect()
                    assert kernel32.GetModuleHandleW(path) is None
                    os.remove(path)
                    results.append((output, x + 1))
            for output, expected in results:
                assert torch.equal(output, expected)
            """
        )
        env = {**os.environ, "OMP_NUM_THREADS": "2", "OMP_DYNAMIC": "FALSE"}
        env.pop("OMP_WAIT_POLICY", None)
        env.pop("KMP_BLOCKTIME", None)
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-X",
                "faulthandler",
                "-c",
                source,
                model_path,
                str(size),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Child return code {result.returncode}\n{result.stdout}\n{result.stderr}",
        )


copy_tests(
    AOTInductorTestsTemplate,
    AOTInductorTestABICompatibleCpu,
    "cpu",
    CPU_TEST_FAILURES,
)


@unittest.skipIf(sys.platform == "darwin", "No CUDA on MacOS")
class AOTInductorTestABICompatibleGpu(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    device = GPU_TYPE
    device_type = GPU_TYPE
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = False
    use_minimal_arrayref_interface = False


copy_tests(
    AOTInductorTestsTemplate,
    AOTInductorTestABICompatibleGpu,
    GPU_TYPE,
    GPU_TEST_FAILURES,
)


# Lazy-autotune-mode-specific failures go here. Inherits regular GPU failures.
GPU_LAZY_AUTOTUNE_TEST_FAILURES = {
    **GPU_TEST_FAILURES,
    # This regression intentionally creates an incorrect fake dtype and
    # expects AOTI runtime validation to catch it.  Lazy autotune dual-wrapper
    # mode runs the generated JIT wrapper during compile, so it fails before
    # the AOTI package can be loaded.
    "test_aoti_custom_op_bad_fake_dtype_fails_fast": fail_gpu(
        ("cuda", "xpu"), is_skip=True
    ),
}


@unittest.skipIf(sys.platform == "darwin", "No CUDA on MacOS")
class AOTInductorTestDualWrapper(TestCase):
    """Run AOTInductor tests with autotune_at_compile_time=False, exercising
    the lazy Triton compile + dual-wrapper-mode codegen path."""

    hw_classification = HardwareClassification.ACCELERATOR

    device = GPU_TYPE
    device_type = GPU_TYPE
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = False
    use_minimal_arrayref_interface = False

    def setUp(self):
        super().setUp()
        ctx = torch._inductor.config.patch("triton.autotune_at_compile_time", False)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)


copy_tests(
    AOTInductorTestsTemplate,
    AOTInductorTestDualWrapper,
    GPU_TYPE,
    GPU_LAZY_AUTOTUNE_TEST_FAILURES,
)


@unittest.skipIf(not torch.backends.mps.is_available(), "No MPS backend available")
class AOTInductorTestABICompatibleMps(TestCase):
    hw_classification = HardwareClassification.MPS

    device = "mps"
    device_type = "mps"
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = False
    use_minimal_arrayref_interface = False


copy_tests(
    AOTInductorTestsTemplate,
    AOTInductorTestABICompatibleMps,
    "mps",
    MPS_TEST_FAILURES,
)


class TestCheckLowerboundConfig(TestCase):
    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    def test_aoti_check_lowerbound_codegen(self):
        """
        Test that check_lowerbound config controls lowerbound check codegen.
        When check_lowerbound=False, no lowerbound checks should be generated.
        """

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = Model()
        batch = Dim("batch", min=2, max=10)
        example_inputs = (torch.randn(4, 3),)

        # Test with check_lowerbound=True (default)
        with config.patch({"aot_inductor.check_lowerbound": True}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile,
                model,
                example_inputs,
                dynamic_shapes={"x": {0: batch}},
            )
            # Should have lowerbound checks
            FileCheck().check_count(
                "dim value is too small",
                1,
                exactly=True,
            ).run(code)

        # Test with check_lowerbound=False
        with config.patch({"aot_inductor.check_lowerbound": False}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile,
                model,
                example_inputs,
                dynamic_shapes={"x": {0: batch}},
            )
            # Should NOT have lowerbound checks
            FileCheck().check_count(
                "dim value is too small",
                0,
                exactly=True,
            ).run(code)


class AOTInductorCompileTimeTests(TestCase):
    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    def test_fx_gm_return_tuple_validation(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                return x + y

        example_inputs = (torch.randn(10, 10), torch.randn(10, 10))

        gm = make_fx(Model(), tracing_mode="symbolic")(*example_inputs)
        with self.assertRaisesRegex(
            AssertionError,
            r"Graph output must be a tuple\(\). This is so that we can avoid "
            "pytree processing of the outputs.",
        ):
            torch._inductor.aot_compile(gm, example_inputs)

    @patch("torch._dynamo.utils.CompileEventLogger.log_instant_event")
    def test_backward_no_op_logging(self, mock_log_instant_event):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return x

        model = Model()
        dummy_input = torch.randn(1, 5)

        from torch._dynamo.utils import CompileEventLogLevel
        from torch._inductor import compile_fx

        graph_module = torch.fx.symbolic_trace(model)
        compile_fx._compile_fx_inner(graph_module, (dummy_input,))
        mock_log_instant_event.assert_called_once_with(
            "backward no-op",
            metadata={"compile_id": None},
            log_level=CompileEventLogLevel.PT2_COMPILE,
        )


class TestCheckUpperboundConfig(TestCase):
    # No hw_classification: this file only runs with a GPU or on macOS (see __main__).

    def test_aoti_check_upperbound_codegen(self):
        """
        Test that check_upperbound config controls upperbound check codegen.
        When check_upperbound=False, no upperbound checks should be generated.
        """

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = Model()
        batch = Dim("batch", min=2, max=10)
        example_inputs = (torch.randn(4, 3),)

        # Test with check_upperbound=True (default)
        with config.patch({"aot_inductor.check_upperbound": True}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile,
                model,
                example_inputs,
                dynamic_shapes={"x": {0: batch}},
            )
            # Should have upperbound checks
            FileCheck().check_count(
                "dim value is too large",
                1,
                exactly=True,
            ).run(code)

        # Test with check_upperbound=False
        with config.patch({"aot_inductor.check_upperbound": False}):
            result, code = run_and_get_cpp_code(
                AOTIRunnerUtil.legacy_compile,
                model,
                example_inputs,
                dynamic_shapes={"x": {0: batch}},
            )
            # Should NOT have upperbound checks
            FileCheck().check_count(
                "dim value is too large",
                0,
                exactly=True,
            ).run(code)


@unittest.skipIf(not HAS_GPU or GPU_TYPE != "cuda", "requires CUDA/ROCm")
class TestAOTITunableOpDynamicDimsGuard(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_dynamic_addmm_loads_tunableop_c_shim(self):
        class Model(torch.nn.Module):
            def forward(self, bias, x, weight):
                return torch.addmm(bias, x, weight)

        model = Model()
        inputs = (
            torch.randn(32, device=GPU_TYPE),
            torch.randn(8, 16, device=GPU_TYPE),
            torch.randn(16, 32, device=GPU_TYPE),
        )
        dynamic_shapes = (None, {0: Dim("batch", min=2, max=16)}, None)
        previous_enabled = torch.cuda.tunable.is_enabled()
        previous_tuning = torch.cuda.tunable.tuning_is_enabled()
        try:
            torch.cuda.tunable.enable(False)
            torch.cuda.tunable.tuning_enable(False)
            expected = model(*inputs)
            package_path, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile,
                model,
                inputs,
                inductor_configs={
                    "cuda.autotune_tunableop_dynamic_dims_wildcard": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN",
                },
                dynamic_shapes=dynamic_shapes,
            )
            self.assertIn("AOTICudaTunableOpDynamicDimsGuard", code)
            self.assertIn("tunable_dynamic_dims_guard(1)", code)
            self.assertNotIn("ATen/cuda/tunable/Tunable.h", code)
            self.assertNotIn("at::cuda::tunable", code)
            optimized = torch._inductor.aoti_load_package(package_path)
            self.assertEqual(optimized(*inputs), expected)
        finally:
            torch.cuda.tunable.enable(previous_enabled)
            torch.cuda.tunable.tuning_enable(previous_tuning)


class TestCppWrapperFallbackProfiling(TestCase):
    """Test RAIIAtenRecordFunctionHandle profiling for kernel paths that the
    device-parametrized AOTInductorTestsTemplate does not reach.

    The StableIValue and Python JIT fallbacks only arise in cpp_wrapper mode
    WITHOUT AOT (torch.compile with config.cpp_wrapper=True), so they are driven
    through get_code, which generates code without compiling or running it
    (avoids ASAN issues). Boxed JIT fallback profiling is checked at runtime in
    test_cpp_wrapper_custom_ops.py. The non-Triton GPU template path is AOT-only
    and needs a GPU, so it goes through AOTIRunnerUtil rather than being
    parametrized over devices.
    """

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    @common_utils.parametrize("enable_kernel_profile", (True, False))
    def test_aoti_profiler_nopython_dispatcher(self, enable_kernel_profile):
        """Test profiling for non-AOT nopython dispatcher path.

        Custom ops with simple types (Tensor -> Tensor) go through
        aoti_torch_call_dispatcher in non-AOT cpp_wrapper mode because they
        are StableIValue-compatible and not in the c-shim.
        """
        with torch.library._scoped_library("proftest", "FRAGMENT") as lib:
            torch.library.define(
                "proftest::nopython_add",
                "(Tensor a) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl(
                "proftest::nopython_add", "CompositeExplicitAutograd", lib=lib
            )
            @torch.library.register_fake("proftest::nopython_add", lib=lib)
            def nopython_add_impl(a: torch.Tensor) -> torch.Tensor:
                return a + 1

            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.ops.proftest.nopython_add(x)

            example_inputs = (torch.randn(4, 4),)
            with config.patch(
                {
                    "cpp_wrapper": True,
                    "cpp.enable_kernel_profile": enable_kernel_profile,
                }
            ):
                compiled = torch.compile(Model())
                codes = get_code(compiled, *example_inputs)
                code = codes[0]
                FileCheck().check("aoti_torch_call_dispatcher").run(code)
                if enable_kernel_profile:
                    FileCheck().check(
                        "RAIIAtenRecordFunctionHandle record_proftest_nopython_add_default_("
                    ).check("aoti_torch_call_dispatcher").run(code)
                else:
                    FileCheck().check_not("RAIIAtenRecordFunctionHandle").run(code)

    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    @common_utils.parametrize("enable_kernel_profile", (True, False))
    def test_aoti_profiler_python_fallback(self, enable_kernel_profile):
        """Test profiling for non-AOT Python fallback path.

        A Tensor?[] return is outside the native boxed-dispatch subset and
        goes through PyObject_CallObject. Tensor[] arguments are supported
        by boxed dispatch, so the return type forces the Python path.
        """
        with torch.library._scoped_library("proftest", "FRAGMENT") as lib:
            torch.library.define(
                "proftest::python_cat",
                "(Tensor[] tensors, int dim=0) -> Tensor?[]",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            # CompositeExplicitAutograd also covers Meta, so it supplies the
            # shape propagation that tracing needs. A separate Python fake impl
            # would additionally require a C++ m.set_python_module companion.
            @torch.library.impl(
                "proftest::python_cat", "CompositeExplicitAutograd", lib=lib
            )
            def python_cat_impl(
                tensors: list[torch.Tensor], dim: int = 0
            ) -> list[torch.Tensor | None]:
                return [torch.cat(tensors, dim=dim)]

            class Model(torch.nn.Module):
                def forward(self, x, y):
                    return torch.ops.proftest.python_cat([x, y])[0]

            example_inputs = (torch.randn(4, 4), torch.randn(4, 4))
            with config.patch(
                {
                    "cpp_wrapper": True,
                    "cpp.enable_kernel_profile": enable_kernel_profile,
                }
            ):
                compiled = torch.compile(Model())
                codes = get_code(compiled, *example_inputs)
                code = codes[0]
                FileCheck().check("PyObject_CallObject").run(code)
                if enable_kernel_profile:
                    # The record precedes the GIL acquisition, so the event
                    # covers waiting for the GIL rather than starting after it.
                    FileCheck().check(
                        "RAIIAtenRecordFunctionHandle record_proftest_python_cat_default_("
                    ).check("py::gil_scoped_acquire_simple").check(
                        "PyObject_CallObject"
                    ).run(code)
                else:
                    FileCheck().check_not("RAIIAtenRecordFunctionHandle").run(code)

    @unittest.skipIf(not SM90OrLater, "CUTLASS mm templates require SM90+")
    @unittest.skipIf(TEST_WITH_ROCM, "CUTLASS backend is not supported on HIP")
    @unittest.skipIf(not HAS_GPU, "requires GPU")
    @unittest.skipIf(
        sys.platform not in ["linux", "win32"],
        "enable_kernel_profile only supported on linux and win32",
    )
    @common_utils.parametrize("enable_kernel_profile", (True, False))
    def test_aoti_profiler_gpu_non_triton(self, enable_kernel_profile):
        """Test profiling for GPU non-Triton kernel call path (CUTLASS/ROCm templates).

        Non-Triton GPU kernels use kernels.{name}() direct calls. This path requires
        max_autotune with CUTLASS backend availability (SM90+).
        """
        # Dense mm only uses CUTLASS 3.x kernels, which need SM90+; on SM80 the
        # CUTLASS backend has no choices and autotuning raises NoValidChoicesError.
        if not SM90OrLater and not TEST_WITH_ROCM:
            raise unittest.SkipTest("CUTLASS mm templates require SM90+")
        from torch._inductor.codegen.cutlass.utils import try_import_cutlass

        if not try_import_cutlass():
            raise unittest.SkipTest("CUTLASS lib not available")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.weight = torch.randn(64, 64, device=device, dtype=torch.float16)

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight)

        model = Model(GPU_TYPE)
        example_inputs = (torch.randn(2, 64, device=GPU_TYPE, dtype=torch.float16),)
        with config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "CUTLASS",
                "cpp.enable_kernel_profile": enable_kernel_profile,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )
            # Non-Triton kernels use direct kernels.{name}() calls. Assert one
            # was selected rather than branching on it: autotuning silently
            # falling back would otherwise leave this test checking nothing.
            kernel_call = re.search(r"kernels\.(\w+)\(", code)
            if kernel_call is None:
                raise AssertionError("autotuning selected no non-Triton kernel")
            name = kernel_call.group(1)
            if enable_kernel_profile:
                FileCheck().check(
                    f"RAIIAtenRecordFunctionHandle record_{name}_("
                ).check(f"kernels.{name}(").run(code)
            else:
                FileCheck().check_not("RAIIAtenRecordFunctionHandle").run(code)


common_utils.instantiate_parametrized_tests(TestCppWrapperFallbackProfiling)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    # cpp_extension N/A in fbcode
    if HAS_GPU or sys.platform == "darwin":
        run_tests(needs="filelock")
