# Owner(s): ["module: inductor"]
import os
import sys
import unittest
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch._inductor.utils import run_and_get_cpp_code
from torch.testing import FileCheck
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_CI,
    IS_FBCODE,
    IS_WINDOWS,
    xfailIf,
)
from torch.testing._internal.inductor_utils import RUN_CPU


# TORCHINDUCTOR_LITE_MODE=1 (the inductor_aoti_fallback CI config) falls back to
# ATen for every op; see LITE_MODE_TEST_FAILURES below.
LITE_MODE = os.environ.get("TORCHINDUCTOR_LITE_MODE") == "1"


if IS_WINDOWS and IS_CI:
    sys.stderr.write(
        "Windows CI does not have necessary dependencies for test_torchinductor yet\n"
    )
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires sympy/functorch/filelock")

if not RUN_CPU:
    # Every test in this file is a CPU test.
    _reason = (
        "CPU tests not selected: no C++ compiler, or the device filter excludes cpu"
    )
    if __name__ == "__main__":
        sys.stderr.write(_reason + "\n")
        sys.exit(0)
    raise unittest.SkipTest(_reason)

try:
    try:
        from .test_aot_inductor import (
            AOTInductorTestsTemplate,
            AOTIRunnerUtil,
            check_model,
            check_model_with_multiple_inputs,
            code_check_count,
        )
        from .test_torchinductor import (
            copy_tests,
            define_custom_op_for_test,
            target_assert_alignment_regex,
            TestFailure,
        )
    except ImportError:
        from test_aot_inductor import (  # @manual
            AOTInductorTestsTemplate,
            AOTIRunnerUtil,
            check_model,
            check_model_with_multiple_inputs,
            code_check_count,
        )
        from test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
            copy_tests,
            define_custom_op_for_test,
            target_assert_alignment_regex,
            TestFailure,
        )
except (unittest.SkipTest, ImportError):
    if __name__ == "__main__":
        sys.exit(0)
    raise


def fail_stack_allocation(is_skip=False):
    return TestFailure(
        (
            "cpu_with_stack_allocation",
            "cpu_with_stack_allocation_and_minimal_arrayref_interface",
        ),
        is_skip=is_skip,
    )


def fail_minimal_arrayref_interface(is_skip=False):
    return TestFailure(
        ("cpu_with_stack_allocation_and_minimal_arrayref_interface",),
        is_skip=is_skip,
    )


class AOTInductorArrayRefTestsTemplate(AOTInductorTestsTemplate):
    def test_proxy_executor_runtime_lookup_handles_arrayref_tensor_inputs(self):
        @torch.library.custom_op(
            "aoti_arrayref_test::proxy_executor_tensor_arg", mutates_args=()
        )
        def proxy_executor_tensor_arg(
            x: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return x + 1, x + 2

        @proxy_executor_tensor_arg.register_fake
        def _(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(x)

        class Model(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y, z = torch.ops.aoti_arrayref_test.proxy_executor_tensor_arg(x)
                return y + z

        example_inputs = (torch.randn(4, device=self.device),)
        model = Model()
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            # run() compiles the generated wrapper.cpp into an AOTI package before
            # loading it, so this catches ArrayRefTensor -> AtenTensorHandle C++
            # compiler failures in the proxy-executor path.
            actual, code = run_and_get_cpp_code(
                AOTIRunnerUtil.run, model, example_inputs
            )

        self.assertTrue(torch.allclose(actual, model(*example_inputs)))
        FileCheck().check("aoti_torch_proxy_executor_call_function").check(
            "borrow_arrayref_tensor_as_tensor("
        ).run(code)

    def test_thread_local_cached_output_uses_brace_init(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                z = torch.matmul(x, y)
                return (z.view(torch.int32),)

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )
        model = Model()
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )

        FileCheck().check("ThreadLocalCachedOutput").check_regex(
            r"cached_output_\d+\{RAIIAtenTensorHandle\("
        ).run(code)

    def test_thread_local_cached_output_uses_brace_init_multi_output(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                z = torch.matmul(x, y)
                return z.view(torch.int32), z.view(torch.float16)

        example_inputs = (
            torch.randn(4, 4, device=self.device),
            torch.randn(4, 4, device=self.device),
        )
        model = Model()
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )

        FileCheck().check("ThreadLocalCachedOutput").check_regex(
            r"cached_output_\d+\{RAIIAtenTensorHandle\("
        ).check("ThreadLocalCachedOutput").check_regex(
            r"cached_output_\d+\{RAIIAtenTensorHandle\("
        ).run(code)

    def test_minimal_arrayref_rejects_non_dense_constant_output(self):
        # See NOTE(arrayref_constant_output).
        if not self.use_minimal_arrayref_interface:
            self.skipTest("only the minimal arrayref interface wraps outputs")

        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.cst = torch.randn(8, 12, device=device)

            def forward(self, x):
                return (x + 1, self.cst[:, :6].t())

        model = Model(self.device)
        example_inputs = (torch.randn(5, device=self.device),)
        with (
            config.patch(
                {
                    "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                    "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
                }
            ),
            self.assertRaisesRegex(Exception, "Returning a non-dense constant"),
        ):
            AOTIRunnerUtil.compile(model, example_inputs)

    def test_minimal_arrayref_non_contiguous_output(self):
        # s[:, :1] is a view with strides (2, 1) into the [8, 2] buffer that the
        # matmul also reads. The arrayref interface hands each output over as a
        # flat buffer of numel() elements, so this output has to be copied into
        # a contiguous buffer; returned as the view, rows 4 to 7 came back as
        # uninitialized memory.
        class Model(torch.nn.Module):
            def forward(self, x, w):
                s = torch.stack([x.sigmoid(), x.relu()], dim=1)
                return s[:, :1], s @ w

        example_inputs = (
            torch.randn(8, device=self.device),
            torch.randn(2, 3, device=self.device),
        )
        model = Model()
        with config.patch(
            {
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            actual = AOTIRunnerUtil.run(model, example_inputs)

        expected = model(*example_inputs)
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])

    def test_simple_v2_interface(self):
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
                "aot_inductor.allow_stack_allocation": self.allow_stack_allocation,
                "aot_inductor.use_minimal_arrayref_interface": self.use_minimal_arrayref_interface,
            }
        ):
            _, code = run_and_get_cpp_code(
                AOTIRunnerUtil.compile, model, example_inputs
            )

        FileCheck().check("AOTInductorModelRunMinimalArrayrefInterfaceV2(").check(
            "constexpr int32_t expected_num_inputs = 2;"
        ).check("constexpr int32_t expected_num_outputs = 1;").check(
            "if (num_inputs != expected_num_inputs)"
        ).check("if (num_outputs != expected_num_outputs)").run(code)
        self.code_check_count(
            model, example_inputs, "AOTInductorModelRunMinimalArrayrefInterface(", 1
        )


# test_failures, xfail by default, set is_skip=True to skip
CPU_TEST_FAILURES = {
    # TODO: error: ‘complex64’ was not declared in this scope
    "test_add_complex": fail_minimal_arrayref_interface(is_skip=True),
    "test_conv_freezing": fail_minimal_arrayref_interface(is_skip=True),
    "test_deconv_freezing": fail_minimal_arrayref_interface(is_skip=True),
    "test_cond_share_predicate": fail_stack_allocation(is_skip=True),
    "test_cond_predicate_on_cpu": fail_stack_allocation(is_skip=True),
    "test_while_loop_with_mixed_device_dynamic_True": fail_stack_allocation(),
    "test_while_loop_with_mixed_device_dynamic_False": fail_stack_allocation(),
    "test_while_loop_with_pytree_inputs": fail_stack_allocation(),
    # ArrayRefTensor outputs do not expose AtenTensorHandle, so this wrapper
    # variant intentionally skips fallback output metadata assertions.
    "test_aoti_custom_op_bad_fake_dtype_fails_fast": fail_stack_allocation(
        is_skip=True
    ),
    # FIXME: failed with Segfault while exiting the Python runtime
    "test_duplicate_constant_folding": fail_stack_allocation(is_skip=True),
    "test_aot_inductor_consts_cpp_build": fail_stack_allocation(is_skip=True),
    "test_stride_with_unbacked_expr": fail_minimal_arrayref_interface(is_skip=True),
    # TODO: error: no member named 'get' in 'ArrayRefTensor<T>' -- a TensorList
    # fallback renders its elements as `<elem>.get()`, which graph inputs do not
    # provide under the minimal arrayref interface.
    "test_aoti_profiler_tensor_list_input_shapes": fail_minimal_arrayref_interface(
        is_skip=True
    ),
    # TODO: use of deleted function RAIIAtenTensorHandle
    "test_dup_unbacked_sym_decl": fail_minimal_arrayref_interface(is_skip=True),
    # TODO: use of deleted function RAIIAtenTensorHandle
    "test_dup_unbacked_sym_decl_with_refinement": fail_minimal_arrayref_interface(
        is_skip=True
    ),
    # https://github.com/pytorch/pytorch/issues/129550
    # https://github.com/pytorch/pytorch/issues/123691
    "test_dynamic_scalar": fail_stack_allocation(is_skip=True),
    # https://github.com/pytorch/pytorch/issues/122980
    "test_fft_c2c": fail_stack_allocation(is_skip=True),
    "test_freezing": fail_minimal_arrayref_interface(is_skip=True),
    "test_linear_freezing": fail_minimal_arrayref_interface(is_skip=True),
    # FIXME: failed with Segfault while exiting the Python runtime
    "test_missing_cubin": fail_stack_allocation(is_skip=True),
    # minimal arrayref interface only works with CPU; test crashes.
    # https://github.com/pytorch/pytorch/issues/122983
    "test_multi_device": fail_minimal_arrayref_interface(is_skip=True),
    # the test segfaults
    "test_repeat_output": fail_stack_allocation(is_skip=True),
    # segfault
    "test_buffer_mutation_1": fail_stack_allocation(is_skip=True),
    # segfault
    "test_buffer_mutation_2": fail_stack_allocation(is_skip=True),
    # segfault
    "test_bool_input": fail_stack_allocation(is_skip=True),
    # segfault
    "test_int_list_input": fail_stack_allocation(is_skip=True),
    # segfault
    # 'AOTInductorTestABICompatibleCpuWithStackAllocation' object has no attribute 'code_check_count'
    "test_buffer_mutation_3": fail_stack_allocation(is_skip=True),
    "test_zero_size_buffer": fail_stack_allocation(is_skip=True),
    # FIXME: failed with Segfault while exiting the Python runtime
    "test_scatter_fallback": fail_stack_allocation(is_skip=True),
    # Looks like the same issue as https://github.com/pytorch/pytorch/issues/122978
    "test_scatter_reduce_fallback": fail_minimal_arrayref_interface(is_skip=True),
    # Looks like the same issue as https://github.com/pytorch/pytorch/issues/122978
    "test_index_put_fallback": fail_minimal_arrayref_interface(is_skip=True),
    # https://github.com/pytorch/pytorch/issues/122984
    "test_index_put_with_none_index": fail_minimal_arrayref_interface(is_skip=True),
    # FIXME: failed with Segfault while exiting the Python runtime
    "test_constant": fail_stack_allocation(is_skip=True),
    # Looks like the same issue as https://github.com/pytorch/pytorch/issues/122978
    "test_shifted_constraint_ranges": fail_stack_allocation(is_skip=True),
    # https://github.com/pytorch/pytorch/issues/123691
    "test_amp_fallback_random": fail_minimal_arrayref_interface(is_skip=True),
    # https://github.com/pytorch/pytorch/issues/123691
    "test_zero_grid_with_unbacked_symbols": fail_minimal_arrayref_interface(
        is_skip=True
    ),
    # failed on MacOS
    "test_zero_grid_with_backed_symbols": fail_stack_allocation(is_skip=True),
    # https://github.com/pytorch/pytorch/issues/122990
    "test_cond_non_tensor_predicates_dynamic_False": fail_stack_allocation(
        is_skip=True
    ),
    # same issue as https://github.com/pytorch/pytorch/issues/122990
    "test_cond_non_tensor_predicates_dynamic_True": fail_stack_allocation(is_skip=True),
    "test_cond_mismatched_branch_output_dynamic_True": fail_stack_allocation(
        is_skip=True
    ),
    "test_cond_mismatched_branch_output_dynamic_False": fail_stack_allocation(
        is_skip=True
    ),
    # https://github.com/pytorch/pytorch/issues/122991
    "test_runtime_checks_complex": fail_stack_allocation(is_skip=True),
    "test_runtime_checks_fp8": fail_stack_allocation(is_skip=True),
    "test_while_loop_simple": fail_stack_allocation(is_skip=True),
    "test_while_loop_nested": fail_stack_allocation(is_skip=True),
    "test_while_loop_with_outer_code": fail_stack_allocation(is_skip=True),
    # TODO: error: cannot convert ArrayRefTensor<float> to AtenTensorHandle
    "test_while_loop_with_outer_buffers": fail_stack_allocation(is_skip=True),
    # Native lowering has existing while_loop ArrayRefTensor/handle conversion
    # gaps. ATen fallback (lite) mode supports these cases and must not xfail.
    **{
        f"test_while_loop_captured_view_handle_lifetime_view_kind_{view_kind}_iterations_{iterations}": fail_stack_allocation()
        for view_kind in ("repeat", "dtype", "slice")
        for iterations in (0, 1, 3)
        if not LITE_MODE
    },
    # TODO: use of undeclared identifier 'float8_e4m3fn' and 'half'
    "test_fp8": fail_minimal_arrayref_interface(is_skip=True),
    "test_size_from_multi_output": fail_stack_allocation(is_skip=True),
    "test_torchvision_transforms_functional_tensor_resize": fail_minimal_arrayref_interface(),
    # TODO: AttributeError: 'ShapeAsConstantBuffer' object has no attribute 'dtype'
    "test_symint_item": fail_minimal_arrayref_interface(is_skip=True),
    # TODO: AttributeError: 'ShapeAsConstantBuffer' object has no attribute 'dtype'
    "test_symbool_item": fail_minimal_arrayref_interface(is_skip=True),
    # TODO: AttributeError: 'ShapeAsConstantBuffer' object has no attribute 'dtype'
    "test_symfloat_item": fail_minimal_arrayref_interface(is_skip=True),
    # Causes a segfault when the process exits
    "test_view_outputs": fail_stack_allocation(is_skip=True),
    "test_pytree_inputs": fail_stack_allocation(is_skip=True),
    "test_duplicated_params": fail_stack_allocation(is_skip=True),
    "test_output_misaligned": fail_stack_allocation(is_skip=True),
    "test_no_args": fail_stack_allocation(is_skip=True),
    "test_fqn": fail_stack_allocation(is_skip=True),
    "test_assert_tensor_meta": fail_stack_allocation(is_skip=True),
    "test_clamp_decomposition": fail_stack_allocation(is_skip=True),
    "test_aoti_constant_tensor_name_collision": fail_stack_allocation(is_skip=True),
    "test_cond_unbacked_symint_closure_dynamic_False": fail_stack_allocation(
        is_skip=True
    ),
    # TODO: no match for operator= between RAIIAtenTensorHandle and ArrayRefTensor
    "test_cond_unbacked_symint_predicate": fail_stack_allocation(),
    "test_empty_cat_dtype_promotion": fail_stack_allocation(is_skip=True),
    "test_pad_fallback": fail_stack_allocation(is_skip=True),
    "test_simple_embed_kernel_binary_False_max_autotune_True": fail_stack_allocation(
        is_skip=True
    ),
    "test_simple_embed_kernel_binary_True_max_autotune_True": fail_stack_allocation(
        is_skip=True
    ),
    "test_const_graph_autotune_opt_in": fail_stack_allocation(is_skip=True),
    # When running test_seq with test_issue_140766, the process segfaults
    "test_seq": fail_stack_allocation(is_skip=True),
    # Non-dense constant outputs are rejected; see
    # test_minimal_arrayref_rejects_non_dense_constant_output.
    "test_return_non_dense_view_constant": fail_minimal_arrayref_interface(
        is_skip=True
    ),
    "test_constant_folding_return_non_dense_view": fail_minimal_arrayref_interface(
        is_skip=True
    ),
}

# Additional failures under lite mode, tracked in
# https://github.com/pytorch/pytorch/issues/199205
LITE_MODE_TEST_FAILURES = {
    # Unsupported return type SymIntType for aten.sym_numel
    "test_size_with_unbacked_add_expr": fail_stack_allocation(),
    # SerializeError: Empty list with type number nyi
    "test_buffer_mutation_and_force_mmap_weights": fail_stack_allocation(),
    "test_conv_freezing": fail_stack_allocation(),
    "test_deconv_freezing": fail_stack_allocation(),
    "test_freezing": fail_stack_allocation(),
    "test_linear_freezing": fail_stack_allocation(),
    # Runtime assert is not emitted
    "test_aoti_runtime_asserts_backed_symint": fail_stack_allocation(),
    # Profiler and debug printer instrumentation is not emitted for fallbacks
    "test_aoti_debug_printer_codegen": fail_stack_allocation(),
    "test_aoti_debug_printer_cpp_kernel": fail_stack_allocation(),
    "test_aoti_profiler_enable_kernel_profile_True_enable_kernel_context_guard_False": fail_stack_allocation(),
    "test_aoti_profiler_enable_kernel_profile_True_enable_kernel_context_guard_True": fail_stack_allocation(),
    "test_aoti_profiler_input_shapes": fail_stack_allocation(),
    "test_aoti_profiler_multi_output_fallback_input_shapes": fail_stack_allocation(),
    "test_aoti_profiler_tensor_list_input_shapes": fail_stack_allocation(),
    "test_kernel_profile_every_kernel_has_context": fail_stack_allocation(),
    "test_kernel_profile_index_put_fallback": fail_stack_allocation(),
    "test_kernel_profile_scatter_fallback": fail_stack_allocation(),
    "test_kernel_profile_scatter_fallback_arg_order": fail_stack_allocation(),
    "test_kernel_profile_template_kernel": fail_stack_allocation(),
    # C++ compile error
    "test_quanatized_int8_linear": fail_stack_allocation(),
    # Wrong results
    "test_return_view_constant": fail_stack_allocation(),
    "test_return_non_dense_view_constant": fail_stack_allocation(),
    # The constant view is a fallback kernel output, so it is not rejected
    "test_minimal_arrayref_rejects_non_dense_constant_output": fail_minimal_arrayref_interface(),
    # Expects split/cat merge passes, which lite mode disables
    "test_simple_split": fail_stack_allocation(),
}

if LITE_MODE:
    # These pass in lite mode
    for name in (
        "test_cond_unbacked_symint_predicate",
        "test_while_loop_with_mixed_device_dynamic_False",
        "test_while_loop_with_mixed_device_dynamic_True",
        "test_while_loop_with_pytree_inputs",
    ):
        del CPU_TEST_FAILURES[name]
    CPU_TEST_FAILURES.update(LITE_MODE_TEST_FAILURES)


class AOTInductorTestABICompatibleCpuWithStackAllocation(TestCase):
    hw_classification = HardwareClassification.CPU
    device = "cpu"
    device_type = "cpu"
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = True
    use_minimal_arrayref_interface = False


copy_tests(
    AOTInductorTestsTemplate,
    AOTInductorTestABICompatibleCpuWithStackAllocation,
    "cpu_with_stack_allocation",
    CPU_TEST_FAILURES,
)


class AOTInductorTestABICompatibleCpuWithStackAllocationAndMinimalArrayRefInterface(
    TestCase
):
    hw_classification = HardwareClassification.CPU
    device = "cpu"
    device_type = "cpu"
    check_model = check_model
    check_model_with_multiple_inputs = check_model_with_multiple_inputs
    code_check_count = code_check_count
    allow_stack_allocation = True
    use_minimal_arrayref_interface = True


if IS_FBCODE:
    # The following tests look like they pass in both pytest and unittest (xml
    # and terminal output say pass), but the process will segfault.  This only
    # happens in OSS CI and is fine internally.
    # See https://github.com/pytorch/pytorch/issues/123691
    copy_tests(
        AOTInductorTestsTemplate,
        AOTInductorTestABICompatibleCpuWithStackAllocationAndMinimalArrayRefInterface,
        "cpu_with_stack_allocation_and_minimal_arrayref_interface",
        CPU_TEST_FAILURES,
    )
    copy_tests(
        AOTInductorArrayRefTestsTemplate,
        AOTInductorTestABICompatibleCpuWithStackAllocationAndMinimalArrayRefInterface,
        "cpu_with_stack_allocation_and_minimal_arrayref_interface",
        CPU_TEST_FAILURES,
    )


class TestCppWrapperCpuSelection(TestCase):
    hw_classification = HardwareClassification.CPU

    # https://github.com/pytorch/pytorch/issues/199205
    @xfailIf(LITE_MODE)
    @patch.dict(os.environ, {"AOTI_RUNTIME_CHECK_INPUTS": "1"})
    def test_fallback_alignment_assert_with_stack_allocation(self):
        def slice2d(x):
            return (3 * x)[..., 1:-15]

        def slice2d_meta(x):
            return torch.empty_like(x)[..., 0:-16]

        op_name = "arrayref_slice2d_incorrect_meta_assert"
        define_custom_op_for_test(op_name, slice2d, slice2d_meta)
        op = getattr(torch.ops.test, op_name)

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cos(op(torch.nn.functional.relu(x)))

        sample = (torch.randn(8, 24),)
        inductor_configs = {
            "aot_inductor.allow_stack_allocation": True,
            "aot_inductor.use_minimal_arrayref_interface": False,
            "alignment_asserts": True,
            "fx_graph_cache": False,
            "implicit_fallbacks": True,
        }
        package_path, code = run_and_get_cpp_code(
            AOTIRunnerUtil.compile,
            Model(),
            sample,
            inductor_configs=inductor_configs,
        )
        FileCheck().check_regex(
            target_assert_alignment_regex(
                cpp_wrapper=True,
                op_name=f"torch.ops.test.{op_name}.default",
            )
        ).run(code)

        aoti_module = torch._inductor.aoti_load_package(package_path)
        expected_error = (
            "Expect the tensor to be 16 bytes aligned. "
            "Fail due to storage_offset=1 itemsize=4"
        )
        with self.assertRaisesRegex(RuntimeError, expected_error):
            aoti_module(*sample)

    def test_cpu_cpp_wrapper_follows_current_stack_allocation_config(self):
        # Regression test: the CPU cpp wrapper class (CppWrapperCpu vs
        # CppWrapperCpuArrayRef) must track the current allow_stack_allocation
        # config at each compile. It used to be frozen at the process's first
        # backend registration, so whichever config was active for the first
        # compile decided the wrapper for the whole process -- making tests that
        # toggle the config order-dependent and flaky.
        from torch._inductor.codegen.common import (
            get_wrapper_codegen_for_device,
            init_backend_registration,
        )
        from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
        from torch._inductor.codegen.cpp_wrapper_cpu_array_ref import (
            CppWrapperCpuArrayRef,
        )

        init_backend_registration()
        with config.patch({"aot_inductor.allow_stack_allocation": True}):
            self.assertIs(
                get_wrapper_codegen_for_device("cpu", cpp_wrapper=True),
                CppWrapperCpuArrayRef,
            )
        with config.patch({"aot_inductor.allow_stack_allocation": False}):
            self.assertIs(
                get_wrapper_codegen_for_device("cpu", cpp_wrapper=True),
                CppWrapperCpu,
            )


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests(needs="filelock")
