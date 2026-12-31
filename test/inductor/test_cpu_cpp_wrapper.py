# Owner(s): ["oncall: cpu inductor"]
import re
import sys
import unittest
from typing import NamedTuple
from unittest import mock

import torch
from torch._inductor import config
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import fresh_cache, run_and_get_cpp_code
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    get_desired_device_type_test_bases,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_MACOS,
    IS_WINDOWS,
    parametrize,
    slowTest,
    TEST_MKL,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import (
    has_cpp_wrapper_for_device,
    HAS_CPU,
    TRITON_HAS_CPU,
)


try:
    try:
        from . import (
            test_cpu_repro,
            test_cpu_select_algorithm,
            test_mkldnn_pattern_matcher,
            test_torchinductor,
            test_torchinductor_dynamic_shapes,
        )
        from .test_aot_inductor_utils import AOTIRunnerUtil
    except ImportError:
        import test_cpu_repro  # @manual=fbcode//caffe2/test/inductor:test_cpu_repro-library
        import test_cpu_select_algorithm  # @manual=fbcode//caffe2/test/inductor:cpu_select_algorithm_cpu-library
        import test_mkldnn_pattern_matcher  # @manual
        import test_torchinductor  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
        import test_torchinductor_dynamic_shapes  # @manual=fbcode//caffe2/test/inductor:test_inductor-library_dynamic_shapes
        from test_aot_inductor_utils import (
            AOTIRunnerUtil,  # @manual=fbcode//caffe2/test/inductor:aot_inductor_utils-library
        )
except unittest.SkipTest:
    if __name__ == "__main__":
        sys.exit(0)
    raise


_desired_test_bases = get_desired_device_type_test_bases()
# Unlike inductor_utils.RUN_CPU, this ignores PYTORCH_TEST_INDUCTOR_RUN_CPU to
# keep this suite's cost out of the nogpu_NO_AVX2 CI job.
RUN_CPU = (
    HAS_CPU
    and any(getattr(x, "device_type", "") == "cpu" for x in _desired_test_bases)
    and not IS_MACOS
    and has_cpp_wrapper_for_device("cpu")
)


class CppWrapperTemplate:
    pass


class TestCppWrapper(InductorTestCase):
    hw_classification = HardwareClassification.CPU
    device = "cpu"

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU,
        "requires CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "cpp",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
            "aot_inductor.embed_kernel_binary": False,
        }
    )
    @parametrize("num_cpu_threads", (None, 0, 2, 4))
    def test_user_defined_triton_cpu_launcher_threads(self, num_cpu_threads):
        import triton
        import triton.language as tl
        from triton.backends.cpu import driver as cpu_driver

        @triton.jit
        def add_with_thread_witness(
            x_ptr, out_ptr, witness_ptr, N: tl.constexpr, BLOCK: tl.constexpr
        ):
            index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + index, index < N, other=0)
            tl.store(out_ptr + index, x + 1, index < N)
            if tl.program_id(0) == 0:
                tl.store(witness_ptr, 0)

        launch_options = (
            {} if num_cpu_threads is None else {"num_cpu_threads": num_cpu_threads}
        )
        expected_threads = 1 if num_cpu_threads in (None, 0) else num_cpu_threads

        class Model(torch.nn.Module):
            def forward(self, x):
                output = torch.empty_like(x)
                witness = torch.zeros(1, dtype=torch.int32, device=x.device)
                torch.library.wrap_triton(add_with_thread_witness)[(4,)](
                    x,
                    output,
                    witness,
                    x.numel(),
                    16,
                    **launch_options,
                )
                return output, witness

        make_launcher = cpu_driver.make_launcher
        recorded_launchers = []

        def recording_launcher(constants, signature, ids):
            self.assertEqual(signature[2], "*i32")
            source = make_launcher(constants, signature, ids)
            start = source.index('extern "C" void run_from_nativert(')
            end = source.rindex("}")
            self.assertGreater(end, start)
            self.assertEqual(source[end + 1 :].strip(), "")
            recorded_launchers.append(source)
            # Observe the generated caller after the real kernel has completed.
            return (
                source[:end]
                + "  static_cast<int32_t*>(args[2])[0] = num_cpu_threads;\n"
                + source[end:]
            )

        previous_driver = triton.runtime.driver.active
        previous_threads = torch.get_num_threads()
        triton.runtime.driver.set_active(cpu_driver.CPUDriver())
        torch.set_num_threads(2)
        try:
            inputs = (torch.arange(64, dtype=torch.float32),)
            with (
                fresh_cache(),
                mock.patch.object(cpu_driver, "make_launcher", recording_launcher),
            ):
                package = AOTIRunnerUtil.compile(Model(), inputs)
                compiled = AOTIRunnerUtil.load_package(package)
                output, witness = compiled(*inputs)
                self.assertEqual(output, inputs[0] + 1)
                self.assertEqual(witness.item(), expected_threads)
                self.assertTrue(recorded_launchers)
        finally:
            torch.set_num_threads(previous_threads)
            triton.runtime.driver.set_active(previous_driver)

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU,
        "requires CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "triton",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
        }
    )
    def test_inductor_generated_triton_cpu_aoti(self):
        import zipfile

        import triton
        from triton.backends.cpu import driver as cpu_driver

        class Model(torch.nn.Module):
            def forward(self, x, y, zero_d_scale, item_scale):
                # Exercises Inductor-generated pointwise + reduction kernels,
                # unwrapped 0-d CPU tensor input (`zero_d_scale`), and an
                # unbacked float scalar (`item_scale.item()`).
                z = (x.clone() + y) * zero_d_scale + item_scale.item()
                return z, z.sum(dim=-1)

        previous_driver = triton.runtime.driver.active
        triton.runtime.driver.set_active(cpu_driver.CPUDriver())
        try:
            x = torch.randn(4, 32, dtype=torch.float32)
            y = torch.randn(4, 32, dtype=torch.float32)
            w = torch.tensor(2.5, dtype=torch.float32)
            s = torch.tensor(0.333, dtype=torch.float32)
            dyn_b = torch.export.Dim("batch", min=0, max=64)
            dynamic_shapes = ({0: dyn_b}, {0: dyn_b}, None, None)
            model = Model()
            with fresh_cache():
                package = AOTIRunnerUtil.compile(
                    model, (x, y, w, s), dynamic_shapes=dynamic_shapes
                )
                with zipfile.ZipFile(package, "r") as zf:
                    wrapper_cpp_names = [
                        n for n in zf.namelist() if n.endswith(".wrapper.cpp")
                    ]
                    self.assertEqual(len(wrapper_cpp_names), 1)
                    wrapper_cpp = zf.read(wrapper_cpp_names[0]).decode("utf-8")
                    self.assertIn("call_triton_", wrapper_cpp)
                    self.assertIn(
                        "if (triton_grid_0 == 0 || triton_grid_1 == 0 || triton_grid_2 == 0) return;",
                        wrapper_cpp,
                    )
                compiled = AOTIRunnerUtil.load_package(package)
                for b in (4, 9, 0):
                    tx = torch.randn(b, 32, dtype=torch.float32)
                    ty = torch.randn(b, 32, dtype=torch.float32)
                    tw = torch.tensor(1.75, dtype=torch.float32)
                    ts = torch.tensor(0.777, dtype=torch.float32)
                    expected = model(tx, ty, tw, ts)
                    actual = compiled(tx, ty, tw, ts)
                    self.assertEqual(actual, expected)
        finally:
            triton.runtime.driver.set_active(previous_driver)

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU,
        "requires CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "triton",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
        }
    )
    def test_triton_op_multi_mutating_reinplace_cpu_aoti(self):
        import triton
        import triton.language as tl
        from triton.backends.cpu import driver as cpu_driver

        @triton.jit
        def multi_mut_kernel(
            x_ptr, out1_ptr, out2_ptr, scratch_ptr, n_elements, BLOCK: tl.constexpr
        ):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < n_elements
            x = tl.load(x_ptr + idx, mask=mask, other=0.0)
            tl.store(scratch_ptr + idx, x * 2.0, mask=mask)
            s = tl.load(scratch_ptr + idx, mask=mask, other=0.0)
            tl.store(out1_ptr + idx, s + 1.0, mask=mask)
            tl.store(out2_ptr + idx, s - 1.0, mask=mask)

        with torch.library._scoped_library("test_cpu_triton_aoti", "FRAGMENT"):

            @torch.library.triton_op(
                "test_cpu_triton_aoti::multi_mut",
                mutates_args=("out1", "out2", "scratch"),
            )
            def multi_mut(
                x: torch.Tensor,
                out1: torch.Tensor,
                out2: torch.Tensor,
                scratch: torch.Tensor,
            ) -> None:
                n = x.numel()
                torch.library.wrap_triton(multi_mut_kernel)[(triton.cdiv(n, 16),)](
                    x, out1, out2, scratch, n, BLOCK=16
                )

            @multi_mut.register_fake
            def _(x, out1, out2, scratch):
                return None

            class Model(torch.nn.Module):
                def forward(self, x):
                    # Mutate the clone and keep its source live across the call.
                    base = x + 1.0
                    out1 = base.clone()
                    out2 = torch.empty_like(x)
                    scratch = torch.empty_like(x)
                    torch.ops.test_cpu_triton_aoti.multi_mut(base, out1, out2, scratch)
                    return out1 + base, out2

            previous_driver = triton.runtime.driver.active
            triton.runtime.driver.set_active(cpu_driver.CPUDriver())
            try:
                inputs = (torch.arange(64, dtype=torch.float32),)
                model = Model()
                with fresh_cache():
                    package = AOTIRunnerUtil.compile(model, inputs)
                    compiled = AOTIRunnerUtil.load_package(package)
                    self.assertEqual(compiled(*inputs), model(*inputs))
            finally:
                triton.runtime.driver.set_active(previous_driver)

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU,
        "requires CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "cpp",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
        }
    )
    @parametrize("embed", (False, True))
    def test_user_defined_triton_cpu_optional_none_and_typed_scalars(self, embed):
        import zipfile

        import triton
        import triton.language as tl
        from triton.backends.cpu import driver as cpu_driver

        from torch._inductor.cpp_builder import can_embed_cpu_triton

        if embed and not can_embed_cpu_triton():
            self.skipTest("static CPU Triton linking requires Linux and objcopy")

        # Kernel parameters can shadow C++ typedefs as well as wrapper locals.
        @triton.jit
        def optional_bias_kernel(
            int32_t,
            bias_ptr,
            out_ptr,
            grid_0,
            _triton_arg_3,
            triton_arg_3,
            BLOCK: tl.constexpr,
        ):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < grid_0
            x = tl.load(int32_t + idx, mask=mask, other=0.0)
            if bias_ptr is not None:
                x = x + tl.load(bias_ptr + idx, mask=mask, other=0.0)
            y = x * _triton_arg_3
            if triton_arg_3:
                y = y + 1.0
            tl.store(out_ptr + idx, y, mask=mask)

        class Model(torch.nn.Module):
            def forward(self, x):
                out = torch.empty_like(x)
                n = x.numel()
                torch.library.wrap_triton(optional_bias_kernel)[(triton.cdiv(n, 16),)](
                    x, None, out, n, 2.5, True, BLOCK=16
                )
                return out

        previous_driver = triton.runtime.driver.active
        triton.runtime.driver.set_active(cpu_driver.CPUDriver())
        try:
            inputs = (torch.arange(32, dtype=torch.float32),)
            model = Model()
            with fresh_cache(), config.patch("aot_inductor.embed_kernel_binary", embed):
                package = AOTIRunnerUtil.compile(model, inputs)
                with zipfile.ZipFile(package, "r") as zf:
                    wrapper_cpp_names = [
                        n for n in zf.namelist() if n.endswith(".wrapper.cpp")
                    ]
                    self.assertEqual(len(wrapper_cpp_names), 1)
                    wrapper_cpp = zf.read(wrapper_cpp_names[0]).decode("utf-8")
                    if embed:
                        self.assertIn("__aoti_cpu_triton_", wrapper_cpp)
                        self.assertNotIn("loadCpuTritonLauncher(", wrapper_cpp)
                    else:
                        self.assertRegex(
                            wrapper_cpp,
                            r"void\* \w*args_arr\[\] = \{ int32_t\.data_ptr\(\), nullptr, "
                            r"out_ptr\.data_ptr\(\), &\w+, &\w+, &\w+, nullptr \};",
                        )
                    self.assertRegex(
                        wrapper_cpp,
                        r"::int32_t \w+ = static_cast<::int32_t>\(grid_0\);",
                    )
                compiled = AOTIRunnerUtil.load_package(package)
                self.assertEqual(compiled(*inputs), inputs[0] * 2.5 + 1.0)
        finally:
            triton.runtime.driver.set_active(previous_driver)

    def test_cpu_triton_aoti_static_link_toolchain(self):
        from torch._inductor import cpp_builder

        with mock.patch.object(sys, "platform", "darwin"):
            self.assertFalse(cpp_builder.can_embed_cpu_triton())
        with (
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(cpp_builder.shutil, "which", return_value=None),
        ):
            self.assertFalse(cpp_builder.can_embed_cpu_triton())

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU,
        "requires CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "cpp",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
        }
    )
    @parametrize("num_cpu_threads", (1, 2))
    def test_cpu_triton_aoti_static_link_single_so(self, num_cpu_threads):
        import shutil
        import subprocess
        import tempfile
        import zipfile

        import triton
        import triton.language as tl
        from triton.backends.cpu import driver as cpu_driver

        from torch._inductor.cpp_builder import can_embed_cpu_triton

        if not can_embed_cpu_triton():
            self.skipTest("static CPU Triton linking requires Linux and objcopy")

        @triton.jit
        def scale_add_kernel(
            x_ptr, out_ptr, grid_0, triton_grid_xy, BLOCK: tl.constexpr
        ):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < grid_0
            x = tl.load(x_ptr + idx, mask=mask, other=0.0)
            tl.store(out_ptr + idx, x * triton_grid_xy + 1.0, mask=mask)

        class Model(torch.nn.Module):
            def forward(self, x):
                # Two distinct specializations of the same @triton.jit function
                # (BLOCK=16 and BLOCK=32) verify objcopy symbol disambiguation
                # when statically linking both into one AOTI wrapper .so.
                mid = torch.empty_like(x)
                out = torch.empty_like(x)
                n = x.numel()
                torch.library.wrap_triton(scale_add_kernel)[(triton.cdiv(n, 16),)](
                    x, mid, n, 2.0, BLOCK=16, num_cpu_threads=num_cpu_threads
                )
                torch.library.wrap_triton(scale_add_kernel)[(triton.cdiv(n, 32),)](
                    mid, out, n, 3.0, BLOCK=32, num_cpu_threads=num_cpu_threads
                )
                return out

        previous_driver = triton.runtime.driver.active
        triton.runtime.driver.set_active(cpu_driver.CPUDriver())
        try:
            inputs = (torch.arange(64, dtype=torch.float32),)
            with fresh_cache():
                package = AOTIRunnerUtil.compile(Model(), inputs)
                with zipfile.ZipFile(package, "r") as zf:
                    names = zf.namelist()
                    so_files = [n for n in names if n.endswith(".so")]
                    # Only the main wrapper .so (and optional abicompat .so):
                    # zero sidecar kernel.so / launcher.so files.
                    sidecar_sos = [
                        n
                        for n in so_files
                        if not n.endswith(".wrapper.so")
                        and not n.endswith(".wrapper_abicompat.so")
                    ]
                    self.assertEqual(
                        sidecar_sos, [], f"unexpected sidecar .so: {so_files}"
                    )

                    wrapper_cpp_names = [n for n in names if n.endswith(".wrapper.cpp")]
                    self.assertEqual(len(wrapper_cpp_names), 1)
                    wrapper_cpp = zf.read(wrapper_cpp_names[0]).decode("utf-8")
                    symbols = re.findall(
                        r'extern "C" __attribute__\(\(visibility\("hidden"\)\)\) '
                        r"void (__aoti_cpu_triton_\w+)\(",
                        wrapper_cpp,
                    )
                    self.assertEqual(len(set(symbols)), 2)
                    self.assertNotIn("loadCpuTritonKernel(", wrapper_cpp)
                    self.assertNotIn("loadCpuTritonLauncher(", wrapper_cpp)
                    if num_cpu_threads == 1:
                        self.assertNotIn("#pragma omp parallel for", wrapper_cpp)
                    else:
                        self.assertIn(
                            f"#pragma omp parallel for schedule(static) num_threads({num_cpu_threads})",
                            wrapper_cpp,
                        )

                    nm = shutil.which("nm")
                    if nm is not None and sys.platform == "linux":
                        for so_name in so_files:
                            with tempfile.NamedTemporaryFile(suffix=".so") as f:
                                f.write(zf.read(so_name))
                                f.flush()
                                dynsyms = subprocess.check_output(
                                    [nm, "-D", "--defined-only", f.name], text=True
                                )
                                leaked = [
                                    line
                                    for line in dynsyms.splitlines()
                                    if "__aoti_cpu_triton_" in line
                                ]
                                self.assertEqual(leaked, [])

                compiled = AOTIRunnerUtil.load_package(package)
                expected = (inputs[0] * 2.0 + 1.0) * 3.0 + 1.0
                self.assertEqual(compiled(*inputs), expected)
        finally:
            triton.runtime.driver.set_active(previous_driver)

    @unittest.skipIf(
        not RUN_CPU or not TRITON_HAS_CPU or not config.is_fbcode(),
        "requires fbcode CPU cpp_wrapper and the Triton CPU backend",
    )
    @config.patch(
        {
            "cpu_backend": "cpp",
            "compile_threads": 1,
            "triton.autotune_at_compile_time": True,
            "aot_inductor.compile_wrapper_opt_level": "O0",
        }
    )
    def test_cpu_triton_aoti_static_link_sleef_math(self):
        import shutil
        import subprocess
        import tempfile
        import zipfile

        import triton
        import triton.language as tl
        from triton.backends.cpu import driver as cpu_driver
        from triton.language.extra import libdevice

        from torch._inductor.cpp_builder import can_embed_cpu_triton

        if not can_embed_cpu_triton():
            self.skipTest("static CPU Triton linking requires Linux and objcopy")

        @triton.jit
        def sleef_math_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < n_elements
            x = tl.load(x_ptr + idx, mask=mask, other=1.0)
            y = tl.exp(x) + tl.log(x + 1.5) + libdevice.tanh(x)
            tl.store(out_ptr + idx, y, mask=mask)

        class Model(torch.nn.Module):
            def forward(self, x):
                out = torch.empty_like(x)
                n = x.numel()
                torch.library.wrap_triton(sleef_math_kernel)[(triton.cdiv(n, 64),)](
                    x, out, n, BLOCK=64, vec_lib="libsleef", num_cpu_threads=1
                )
                return out

        previous_driver = triton.runtime.driver.active
        triton.runtime.driver.set_active(cpu_driver.CPUDriver())
        try:
            inputs = (torch.linspace(0.1, 2.0, 128, dtype=torch.float32),)
            with fresh_cache():
                package = AOTIRunnerUtil.compile(Model(), inputs)
                with zipfile.ZipFile(package, "r") as zf:
                    so_names = [
                        n
                        for n in zf.namelist()
                        if n.endswith((".wrapper.so", ".wrapper_abicompat.so"))
                    ]
                    self.assertGreaterEqual(len(so_names), 1)
                    readelf = shutil.which("readelf")
                    nm = shutil.which("nm")
                    self.assertIsNotNone(readelf)
                    self.assertIsNotNone(nm)
                    for so_name in so_names:
                        so_bytes = zf.read(so_name)
                        with tempfile.NamedTemporaryFile(suffix=".so") as f:
                            f.write(so_bytes)
                            f.flush()
                            needed = subprocess.check_output(
                                [readelf, "-d", f.name], text=True
                            )
                            self.assertNotIn("libsleef", needed)
                            dynsyms = subprocess.check_output(
                                [nm, "-D", "--defined-only", f.name], text=True
                            )
                            sleef_exports = [
                                line for line in dynsyms.splitlines() if "Sleef" in line
                            ]
                            self.assertEqual(sleef_exports, [])
                            defined_syms = subprocess.check_output(
                                [nm, "--defined-only", f.name], text=True
                            )
                            self.assertIn("Sleef_", defined_syms)

                compiled = AOTIRunnerUtil.load_package(package)
                x = inputs[0]
                expected = torch.exp(x) + torch.log(x + 1.5) + torch.tanh(x)
                self.assertEqual(compiled(x), expected, atol=1e-5, rtol=1e-5)
        finally:
            triton.runtime.driver.set_active(previous_driver)

    def _check_freed_before_next_call(self, code, calls):
        # calls: (a line of each call that names its unused outputs, those
        # names), in code order. Each unused output must be reset before the
        # next call, not at the end of the wrapper.
        self.assertTrue(calls)
        for i, (line, names) in enumerate(calls):
            check = FileCheck().check(line)
            for name in names:
                check = check.check(f"{name}.reset();")
            if i + 1 < len(calls):
                check = check.check(calls[i + 1][0])
            check.run(code)

    @unittest.skipIf(not RUN_CPU, "requires the CPU cpp_wrapper backend")
    @config.patch(cpp_wrapper=True)
    def test_unused_fallback_outputs_freed(self):
        # Each layer uses only the first output of two multi-output fallbacks:
        # SDPA through the C shim and a custom op through the dispatcher.
        n_layers = 3

        class Model(torch.nn.Module):
            def forward(self, x):
                for _ in range(n_layers):
                    sdpa = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
                    x = x + sdpa(x, x, x)[0]
                    x = torch.ops.cpp_wrapper_unused_outputs.two(x)[0]
                return x

        with torch.library._scoped_library(
            "cpp_wrapper_unused_outputs", "FRAGMENT"
        ) as lib:
            lib.define("two(Tensor x) -> (Tensor, Tensor)")
            lib.impl("two", lambda x: (x.sin(), x.cos()), "CompositeExplicitAutograd")
            torch.library.register_fake(
                "cpp_wrapper_unused_outputs::two",
                lambda x: (torch.empty_like(x), torch.empty_like(x)),
                lib=lib,
            )

            x = torch.randn(2, 4, 64, 16)
            with torch.no_grad():
                actual, code = run_and_get_cpp_code(torch.compile(Model()), x)
                self.assertEqual(actual, Model()(x))

        second_output = r"(\w+) = torch::stable::detail::to<AtenTensorHandle>\(dispatch_vars\[1\]\);"
        calls = []
        in_custom_op = False
        for line in code.splitlines():
            if "_scaled_dot_product_flash_attention_for_cpu(" in line:
                # The unused logsumexp is the last output.
                calls.append((line, re.findall(r"&(\w+)_handle", line)[-1:]))
            elif 'aoti_torch_call_dispatcher("cpp_wrapper_unused_outputs::two"' in line:
                in_custom_op = True
            elif in_custom_op and (m := re.search(second_output, line)):
                calls.append((line, [m.group(1)]))
                in_custom_op = False
        self.assertEqual(len(calls), 2 * n_layers)
        self._check_freed_before_next_call(code, calls)

    @unittest.skipIf(not RUN_CPU, "requires the CPU cpp_wrapper backend")
    @unittest.skipIf(
        not torch.backends.mkldnn.is_available() or IS_WINDOWS,
        "requires mkldnn, not on Windows",
    )
    @torch._dynamo.config.patch(allow_rnn=True)
    @config.patch(cpp_wrapper=True, freezing=True)
    def test_unused_mkldnn_rnn_outputs_freed(self):
        # Each mkldnn_rnn_layer call also returns hy, cy and a dummy workspace,
        # which are unused when only the LSTM output is returned.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = torch.nn.LSTM(16, 32, num_layers=2)

            def forward(self, x):
                return self.lstm(x)[0]

        model = Model().eval()
        x = torch.randn(5, 3, 16)
        with torch.no_grad():
            actual, code = run_and_get_cpp_code(torch.compile(model), x)
            self.assertEqual(actual, model(x))

        calls = [
            (line, re.findall(r"&(\w+)_handle", line)[1:])
            for line in code.splitlines()
            if "mkldnn_rnn_layer(" in line
        ]
        self.assertEqual([len(names) for _, names in calls], [3, 3])
        self._check_freed_before_next_call(code, calls)


instantiate_parametrized_tests(TestCppWrapper)


class DynamicShapesCppWrapperCpuTests(InductorTestCase):
    hw_classification = HardwareClassification.CPU
    device = "cpu"


test_failures_cpp_wrapper = {
    # conv2d will fallback for dynamic shapes; the fallback path is not yet supported
    "test_conv2d_unary_cpu_dynamic_shapes": test_torchinductor.TestFailure(
        ("cpp_wrapper",), is_skip=True
    ),
    "test_conv2d_binary_inplace_fusion_failed_cpu_dynamic_shapes": test_torchinductor.TestFailure(
        ("cpp_wrapper",), is_skip=True
    ),
    "test_conv2d_binary_inplace_fusion_pass_cpu_dynamic_shapes": test_torchinductor.TestFailure(
        ("cpp_wrapper",), is_skip=True
    ),
    # aten._native_multi_head_attention.default is not yet supported for dynamic shapes
    "test_multihead_attention_cpu_dynamic_shapes": test_torchinductor.TestFailure(
        ("cpp_wrapper",), is_skip=True
    ),
}
if TEST_WITH_ROCM:
    test_failures_cpp_wrapper.update(
        {
            "test_linear_packed": test_torchinductor.TestFailure(
                ("cpp_wrapper"), is_skip=True
            ),
            "test_linear_packed_dynamic_shapes": test_torchinductor.TestFailure(
                ("cpp_wrapper"), is_skip=True
            ),
        }
    )


def make_test_case(
    name,
    device,
    tests,
    condition=True,
    slow=False,
    func_inputs=None,
    code_string_count=None,
    test_build_separate=False,
):
    test_name = f"{name}_{device}" if device else name
    if code_string_count is None:
        code_string_count = {}

    func = getattr(tests, test_name)
    if not callable(func):
        raise AssertionError("not a callable")
    func = slowTest(func) if slow else func
    new_test_name = f"{test_name}_separate" if test_build_separate else test_name

    @config.patch(
        cpp_wrapper=True,
        cpp_wrapper_build_separate=test_build_separate,
    )
    def fn(self):
        tests.setUpClass()
        tests.setUp()
        try:
            with torch._C._PreserveDispatchKeyGuard():
                torch._C._dispatch_tls_set_dispatch_key_included(
                    torch._C.DispatchKey.Dense, True
                )

                _, code = test_torchinductor.run_and_get_cpp_code(
                    func, *func_inputs if func_inputs else []
                )
                # If a test generates no code, skip the remaining checks.  This can
                # happen for tests validating build-dependent features (e.g. datatypes
                # that are available on some platforms and not others).
                if code:
                    if test_build_separate:
                        self.assertIn("kernel_src", code)
                    self.assertIn("CppWrapperCodeCache", code)
                    self.assertTrue(
                        all(
                            code.count(string) == code_string_count[string]
                            for string in code_string_count
                        )
                    )
        finally:
            tests.tearDown()
            tests.tearDownClass()

    fn.__name__ = new_test_name
    import copy

    fn.__dict__ = copy.deepcopy(func.__dict__)
    if condition:
        setattr(
            CppWrapperTemplate,
            new_test_name,
            fn,
        )


if RUN_CPU:

    class BaseTest(NamedTuple):
        name: str
        device: str = "cpu"
        tests: InductorTestCase = test_torchinductor.CpuTests()
        condition: bool = True
        slow: bool = False
        func_inputs: list = None
        code_string_count: dict = {}
        test_build_separate: bool = False

    for item in [
        BaseTest("test_add_complex"),
        BaseTest("test_add_complex", test_build_separate=True),
        BaseTest("test_add_complex4"),
        BaseTest("test_add_complex4", test_build_separate=True),
        BaseTest("test_as_strided"),  # buffer reuse
        BaseTest("test_bernoulli1_combo_kernels_False"),
        BaseTest("test_bernoulli1_combo_kernels_True"),
        BaseTest("test_bitwise"),  # int32
        BaseTest("test_bmm1"),
        BaseTest("test_bmm1", test_build_separate=True),
        BaseTest("test_bmm2"),
        BaseTest("test_cat"),  # alias
        BaseTest(
            "test_conv2d_binary_inplace_fusion_failed",
            "cpu",
            test_mkldnn_pattern_matcher.TestPatternMatcher(),
            condition=torch.backends.mkldnn.is_available(),
            func_inputs=[
                ["aoti_torch_cpu_mkldnn__convolution_pointwise_binary("],
                ["aoti_torch_cpu_mkldnn__convolution_pointwise_binary_("],
            ],
        ),
        BaseTest(
            "test_conv2d_binary_inplace_fusion_pass",
            "cpu",
            test_mkldnn_pattern_matcher.TestPatternMatcher(),
            condition=torch.backends.mkldnn.is_available(),
            func_inputs=[
                ["aoti_torch_cpu_mkldnn__convolution_pointwise_binary_("],
                ["aoti_torch_cpu_mkldnn__convolution_pointwise_binary("],
            ],
        ),
        BaseTest(
            "test_conv2d_unary",
            "cpu",
            test_mkldnn_pattern_matcher.TestPatternMatcherGenericCPU(),
            condition=torch.backends.mkldnn.is_available(),
            slow=True,
        ),
        BaseTest("test_conv_transpose2d_packed", "cpu", test_cpu_repro.CPUReproTests()),
        BaseTest("test_cumsum"),
        BaseTest("test_custom_op_1"),
        BaseTest("test_custom_op_2"),
        BaseTest("test_custom_op_3"),
        BaseTest("test_dtype_sympy_expr"),
        BaseTest("test_embedding_bag"),  # test default FallbackKernel
        BaseTest("test_index_put1"),
        BaseTest("test_index_put_deterministic_fallback"),
        BaseTest("test_adding_tensor_offsets"),
        BaseTest("test_inductor_layout_optimization_input_mutations"),
        BaseTest("test_int_div", "", test_cpu_repro.CPUReproTests()),
        BaseTest("test_int8_weight_only_quant"),
        BaseTest("test_linear1"),
        BaseTest("test_linear2"),
        *[
            BaseTest(func, "", test_cpu_select_algorithm.TestSelectAlgorithmCPU())
            for func in dir(test_cpu_select_algorithm.TestSelectAlgorithmCPU())
            if func.startswith(
                (
                    # skip for now since it's flaky:
                    # https://github.com/pytorch/pytorch/actions/runs/19916391966/job/57096613509?pr=169151
                    "test_linear_with_pointwise",
                    "test_grouped_linear",
                )
            )
        ],
        BaseTest("test_polar"),
        BaseTest(
            "test_linear_binary",
            "",
            test_mkldnn_pattern_matcher.TestPatternMatcher(),
            torch.backends.mkldnn.is_available()
            and torch.ops.mkldnn._is_mkldnn_bf16_supported(),
        ),
        BaseTest(
            "test_linear_packed",
            "",
            test_cpu_repro.CPUReproTests(),
            torch.backends.mkldnn.is_available()
            and (
                torch.ops.mkldnn._is_mkldnn_bf16_supported()
                or torch.ops.mkldnn._is_mkldnn_fp16_supported()
            ),
        ),
        *[
            BaseTest(
                func,
                "",
                test_cpu_repro.CPUReproTests(),
                condition=torch.backends.mkldnn.is_available() and not IS_WINDOWS,
            )
            for func in dir(test_cpu_repro.CPUReproTests())
            if func.startswith("test_lstm_packed_change_input_sizes")
        ],
        BaseTest("test_max_pool2d6_dilation_1"),
        BaseTest("test_max_pool2d6_dilation_2"),
        BaseTest(
            "test_mkl_linear", "", test_cpu_repro.CPUReproTests(), condition=TEST_MKL
        ),
        BaseTest("test_mm_views"),
        BaseTest("test_multihead_attention", "cpu", test_cpu_repro.CPUReproTests()),
        BaseTest(
            "test_multi_threading",
            condition=not IS_WINDOWS,
            # Two threads compile, so we expect the output code to be printed twice.
            code_string_count={"py::gil_scoped_release_simple release;": 2},
        ),
        BaseTest("test_profiler_mark_wrapper_call"),
        BaseTest("test_randint"),
        BaseTest("test_randn_with_dtype_and_device"),
        BaseTest("test_reduction1"),  # Reduction
        BaseTest("test_relu"),  # multiple inputs
        BaseTest("test_repeat_interleave", "", test_cpu_repro.CPUReproTests()),
        BaseTest(
            "test_codegen_int_array_var_cache", "", test_cpu_repro.CPUReproTests()
        ),
        BaseTest("test_scalar_input"),
        BaseTest("test_scalar_output"),
        BaseTest("test_scaled_dot_product_attention"),
        BaseTest("test_scatter1"),
        BaseTest("test_scatter2"),
        BaseTest("test_scatter3"),
        BaseTest("test_scatter4"),
        BaseTest("test_scatter5"),
        BaseTest("test_scatter6"),
        BaseTest("test_scatter_reduce1"),
        BaseTest("test_scatter_reduce2"),
        BaseTest("test_scatter_reduce3"),
        BaseTest("test_silu"),  # single input, single output
        BaseTest("test_sort"),
        BaseTest("test_sum_dtype"),  # float64
        BaseTest("test_sum_int"),  # bool, int64, int8, uint8
        BaseTest("test_tensor2"),  # constant input
        BaseTest(
            "test_transpose", code_string_count={".reset();": 2}
        ),  # multiple outputs, buffer clear
        BaseTest("test_view_as_complex"),
        BaseTest("test_view_as_real"),
    ]:
        make_test_case(
            item.name,
            item.device,
            item.tests,
            item.condition,
            item.slow,
            item.func_inputs,
            item.code_string_count,
            item.test_build_separate,
        )

    test_torchinductor.copy_tests(
        CppWrapperTemplate,
        TestCppWrapper,
        "cpp_wrapper",
        test_failures_cpp_wrapper,
    )

    DynamicShapesCppWrapperTemplate = (
        test_torchinductor_dynamic_shapes.make_dynamic_cls(CppWrapperTemplate)
    )

    test_torchinductor.copy_tests(
        DynamicShapesCppWrapperTemplate,
        DynamicShapesCppWrapperCpuTests,
        "cpp_wrapper",
        test_failures_cpp_wrapper,
        xfail_prop="_expected_failure_dynamic_wrapper",
    )


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if RUN_CPU:
        run_tests(needs="filelock")
