# Owner(s): ["module: inductor"]
import os
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from torch import _dynamo as dynamo, _inductor as inductor
from torch._inductor import config, cpp_builder, cpu_vec_isa
from torch._inductor.codecache import _cuda_fatbin_command, write
from torch._inductor.cpp_builder import (
    BuildOptionsBase,
    CppBuilder,
    CppOptions,
    CppTorchOptions,
)
from torch._inductor.cpu_vec_isa import invalid_vec_isa
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import gen_gm_and_inputs, run_and_get_code
from torch.fx import symbolic_trace
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.inductor_utils import HAS_CPU


_IS_MACOS = sys.platform.startswith("darwin")
_IS_WINDOWS = sys.platform == "win32"


def safe_command_output(cmd, timeout=30):
    try:
        return subprocess.check_output(
            cmd,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            shell=isinstance(cmd, str),
        ).strip()
    except subprocess.CalledProcessError as e:
        return f"run failed（error code {e.returncode}）: {e.output.strip()}"
    except subprocess.TimeoutExpired:
        return "runt timeout"


class MyModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(10, 10)
        self.b = torch.nn.Linear(10, 10)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.relu(self.a(x))
        x = torch.sigmoid(self.b(x))
        return x


class MyModule2(MyModule):
    def forward(self, x):  # takes a dict of list
        a, b = x["key"]
        return {"result": super().forward(a) + b}


class MyModule3(MyModule):
    def forward(self, x):
        return (super().forward(x),)


class TestStandaloneInductor(TestCase):
    """
    These test check that you can call TorchInductor directly without
    going through TorchDynamo.
    """

    hw_classification = HardwareClassification.GENERIC

    def _clear_cpp_builder_compiler_caches(self):
        for func in (
            cpp_builder._compiler_version_string,
            cpp_builder._is_apple_clang,
            cpp_builder._is_clang,
            cpp_builder._is_gcc,
            cpp_builder._is_intel_compiler,
            cpp_builder.get_compiler_version_info,
        ):
            func.cache_clear()

    def test_inductor_via_fx(self):
        mod = MyModule3().eval()
        inp = torch.randn(10)
        correct = mod(inp)
        mod_opt = inductor.compile(symbolic_trace(mod), [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_fx_tensor_return(self):
        mod = MyModule().eval()
        inp = torch.randn(10)
        correct = mod(inp)
        mod_opt = inductor.compile(symbolic_trace(mod), [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_fx_dict_input(self):
        mod = MyModule2().eval()
        inp = {"key": [torch.randn(10), torch.randn(10)]}
        correct = mod(inp)
        mod_opt = inductor.compile(symbolic_trace(mod), [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_make_fx(self):
        mod = MyModule().eval()
        inp = torch.randn(10)
        correct = mod(inp)
        mod_opt = inductor.compile(make_fx(mod)(inp), [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_bare_module(self):
        mod = MyModule3().eval()
        inp = torch.randn(10)
        correct = mod(inp)
        # no FX graph at all (mod must return list/tuple in this case)
        mod_opt = inductor.compile(mod, [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_export1(self):
        mod = MyModule3().eval()
        inp = torch.randn(10)
        correct = mod(inp)
        gm, _ = dynamo.export(mod, inp, aten_graph=True)
        mod_opt = inductor.compile(gm, [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_export2(self):
        mod = MyModule2().eval()
        inp = {"key": [torch.randn(10), torch.randn(10)]}
        correct = mod(inp)
        gm, _ = dynamo.export(mod, inp)
        mod_opt = inductor.compile(gm, [inp])
        actual = mod_opt(inp)
        self.assertEqual(actual, correct)

    def test_inductor_via_op_with_multiple_outputs(self):
        x1 = torch.randn((2, 512, 128))
        x2 = [128]
        x3 = torch.randn(128)
        x4 = torch.randn((128,))
        x5 = 1e-6
        mod, inp = gen_gm_and_inputs(
            torch.ops.aten.native_layer_norm.default, (x1, x2, x3, x4, x5), {}
        )
        mod_opt = inductor.compile(mod, inp)
        self.assertEqual(mod(*inp), mod_opt(*inp))

    @mock.patch.dict(os.environ, {"TORCHINDUCTOR_DEBUG_COMPILE": "1"})
    def test_inductor_generate_debug_compile(self):
        cpp_code = """
        int main(){
            return 0;
        }
        """

        _, source_path = write(
            cpp_code,
            "cpp",
        )
        build_option = CppOptions()
        cpp_builder = CppBuilder(
            name="test_compile",
            sources=source_path,
            output_dir=os.path.dirname(source_path),
            BuildOption=build_option,
        )
        cpp_builder.build()
        binary_path = cpp_builder.get_target_file_path()

        """
        When we turn on generate debug compile.
        On Windows, it should create a [module_name].pdb file. It helps debug by WinDBG.
        On Linux, it should create some debug sections in binary file.
        """

        def check_linux_debug_section(module_path: str):
            check_cmd = shlex.split(f"readelf -S {module_path}")
            output = safe_command_output(check_cmd)
            has_debug_sym = ".debug_info" in output
            self.assertEqual(has_debug_sym, True)

        def check_windows_pdb_exist(module_path: str):
            file_name_no_ext = os.path.splitext(module_path)[0]
            file_name_pdb = f"{file_name_no_ext}.pdb"
            has_pdb_file = os.path.exists(file_name_pdb)
            self.assertEqual(has_pdb_file, True)

        if _IS_WINDOWS:
            check_windows_pdb_exist(binary_path)
        elif _IS_MACOS:
            pass  # MacOS not sure that if it should be works.
        else:
            check_linux_debug_section(binary_path)

    @unittest.skipIf(_IS_WINDOWS or _IS_MACOS, "fbcode linker script is Linux-only")
    def test_fbcode_local_build_uses_absolute_linker_script(self):
        fake_build_paths = types.SimpleNamespace(
            cc_include="cc_include",
            glibc_include="glibc_include",
            glibc_lib="glibc_lib",
            libgcc_arch_include="libgcc_arch_include",
            libgcc_backward_include="libgcc_backward_include",
            libgcc_include="libgcc_include",
            linux_kernel_include="linux_kernel_include",
            openmp_include="openmp_include",
            python_include="python_include",
            sleef_include="sleef_include",
        )

        with (
            mock.patch.object(
                cpp_builder,
                "config",
                types.SimpleNamespace(is_fbcode=lambda: True),
            ),
            mock.patch.object(
                cpp_builder, "build_paths", fake_build_paths, create=True
            ),
        ):
            _, _, _, local_ldflags = cpp_builder._setup_standard_sys_libs(
                "clang++",
                aot_mode=False,
                use_relative_path=False,
                cpp_stdlib="libstdc++",
            )
            _, _, _, relative_ldflags = cpp_builder._setup_standard_sys_libs(
                "clang++",
                aot_mode=False,
                use_relative_path=True,
                cpp_stdlib="libstdc++",
            )

        self.assertIn(f"Wl,--script={cpp_builder._LINKER_SCRIPT}", local_ldflags)
        self.assertIn("Wl,--script=script.ld", relative_ldflags)

    @mock.patch.dict(os.environ, {"TORCHINDUCTOR_DEBUG_SYMBOL": "1"})
    def test_inductor_generate_debug_symbol(self):
        cpp_code = """
        int main(){
            return 0;
        }
        """

        _, source_path = write(
            cpp_code,
            "cpp",
        )
        build_option = CppOptions()
        cpp_builder = CppBuilder(
            name="test_symbol",
            sources=source_path,
            output_dir=os.path.dirname(source_path),
            BuildOption=build_option,
        )
        cpp_builder.build()
        binary_path = cpp_builder.get_target_file_path()

        """
        When we turn on generate debug symbol.
        On Windows, it should create a [module_name].pdb file. It helps debug by WinDBG.
        On Linux, it should create some debug sections in binary file.
        """

        def check_linux_debug_section(module_path: str):
            check_cmd = shlex.split(f"readelf -S {module_path}")
            output = safe_command_output(check_cmd)
            has_debug_sym = ".debug_info" in output
            self.assertEqual(has_debug_sym, True)

        def check_windows_pdb_exist(module_path: str):
            file_name_no_ext = os.path.splitext(module_path)[0]
            file_name_pdb = f"{file_name_no_ext}.pdb"
            has_pdb_file = os.path.exists(file_name_pdb)
            self.assertEqual(has_pdb_file, True)

        if _IS_WINDOWS:
            check_windows_pdb_exist(binary_path)
        elif _IS_MACOS:
            pass  # MacOS not sure that if it should be works.
        else:
            check_linux_debug_section(binary_path)

    def _aot_cpp_arch_flags(self):
        build_option = CppTorchOptions(
            aot_mode=True,
            compile_only=True,
            vec_isa=invalid_vec_isa,
        )
        return [
            flag
            for flag in build_option.get_cflags()
            if flag.startswith(("march=", "mcpu="))
        ]

    @unittest.skipIf(config.is_fbcode(), "fbcode does not emit CPU architecture flags")
    @unittest.skipIf(
        _IS_WINDOWS, "cpp.march maps to -march/-mcpu, which MSVC-style compilers lack"
    )
    def test_aot_cpp_march_config(self):
        with (
            config.patch({"cpp.march": "x86-64"}),
            mock.patch(
                "torch._inductor.cpp_builder.platform.machine",
                return_value="x86_64",
            ),
        ):
            arch_flags = self._aot_cpp_arch_flags()
        self.assertEqual(arch_flags, ["march=x86-64"])

    @unittest.skipIf(config.is_fbcode(), "fbcode does not emit CPU architecture flags")
    @unittest.skipIf(
        _IS_WINDOWS, "cpp.march maps to -march/-mcpu, which MSVC-style compilers lack"
    )
    def test_aot_cpp_march_config_ppc64le(self):
        with (
            config.patch({"cpp.march": "power9"}),
            mock.patch(
                "torch._inductor.cpp_builder.platform.machine",
                return_value="ppc64le",
            ),
        ):
            arch_flags = self._aot_cpp_arch_flags()
        self.assertEqual(arch_flags, ["mcpu=power9"])

    @unittest.skipIf(config.is_fbcode(), "fbcode does not emit CPU architecture flags")
    def test_cpp_march_config_can_disable_arch_flag(self):
        with config.patch({"cpp.march": ""}):
            arch_flags = self._aot_cpp_arch_flags()
        self.assertEqual(arch_flags, [])

    @unittest.skipIf(_IS_WINDOWS, "compiler command splitting is for POSIX shells")
    def test_cpp_compiler_search_splits_compiler_command(self):
        cpp_builder.cpp_compiler_search.cache_clear()

        def fake_check_output(cmd, *args, **kwargs):
            self.assertEqual(cmd, ["zig", "c++", "--version"])
            return b"clang version fake-zig"

        try:
            with mock.patch("subprocess.check_output", side_effect=fake_check_output):
                self.assertEqual(
                    cpp_builder.cpp_compiler_search(("zig c++",)), "zig c++"
                )
        finally:
            cpp_builder.cpp_compiler_search.cache_clear()

    @unittest.skipIf(_IS_WINDOWS, "compiler command splitting is for POSIX shells")
    def test_compiler_version_info_splits_compiler_command(self):
        self._clear_cpp_builder_compiler_caches()

        try:
            with mock.patch(
                "subprocess.check_output",
                return_value=b"clang version fake-zig\nTarget: fake\n",
            ) as check_output_mock:
                self.assertEqual(
                    cpp_builder.get_compiler_version_info("zig c++"),
                    "clang version fake-zig_Target: fake_",
                )
            self.assertEqual(
                check_output_mock.call_args[0][0],
                ["zig", "c++", "-v"],
            )
        finally:
            self._clear_cpp_builder_compiler_caches()

    @unittest.skipIf(_IS_WINDOWS, "compiler command splitting is for POSIX shells")
    def test_is_clang_uses_version_output_for_multiword_compiler(self):
        self._clear_cpp_builder_compiler_caches()

        def fake_check_output(cmd, *args, **kwargs):
            self.assertEqual(cmd, ["zig", "c++", "--version"])
            return b"clang version fake-zig\nTarget: fake\n"

        try:
            with mock.patch("subprocess.check_output", side_effect=fake_check_output):
                self.assertTrue(cpp_builder._is_clang("zig c++"))
                self.assertFalse(cpp_builder._is_gcc("zig c++"))
        finally:
            self._clear_cpp_builder_compiler_caches()

    @unittest.skipIf(_IS_WINDOWS, "compiler command splitting is for POSIX shells")
    def test_is_clang_preserves_apple_clang_detection(self):
        self._clear_cpp_builder_compiler_caches()

        try:
            with (
                mock.patch("torch._inductor.cpp_builder.sys.platform", "darwin"),
                mock.patch(
                    "subprocess.check_output",
                    return_value=b"Apple LLVM version 10.0.0 (clang-1000.0.42)\n",
                ),
            ):
                self.assertTrue(cpp_builder._is_apple_clang("gcc"))
                self.assertTrue(cpp_builder._is_clang("gcc"))
                self.assertFalse(cpp_builder._is_gcc("gcc"))
        finally:
            self._clear_cpp_builder_compiler_caches()

    @unittest.skipIf(_IS_WINDOWS, "compiler command splitting is for POSIX shells")
    def test_cpp_options_use_clang_identity_for_multiword_compiler(self):
        self._clear_cpp_builder_compiler_caches()

        def fake_check_output(cmd, *args, **kwargs):
            self.assertEqual(cmd, ["zig", "c++", "--version"])
            return b"clang version fake-zig\nTarget: fake\n"

        try:
            with (
                config.patch({"cpp.march": ""}),
                mock.patch("subprocess.check_output", side_effect=fake_check_output),
                mock.patch(
                    "torch._inductor.cpp_builder.platform.system",
                    return_value="Darwin",
                ),
                mock.patch("torch._inductor.cpp_builder.sys.platform", "darwin"),
                mock.patch("torch._inductor.cpp_builder.is_gcc", return_value=False),
            ):
                cflags = cpp_builder.get_cpp_options(
                    "zig c++", do_link=True, warning_all=False
                )[2]

            self.assertTrue(
                any(flag.endswith("ignored-optimization-argument") for flag in cflags)
            )
            self.assertIn("undefined dynamic_lookup", cflags)
        finally:
            self._clear_cpp_builder_compiler_caches()

    def test_is_msvc_cl_handles_invalid_help_bytes(self):
        help_output = (
            b"Compilateur d'optimisation Microsoft (R) C/C++ version"
            b"\xff19.35.32216.1\r\n"
        )
        completed_process = subprocess.CompletedProcess(
            ["cl", "/help"], 0, stdout=help_output
        )

        cpp_builder._is_msvc_cl.cache_clear()
        try:
            # Keep decode settings strict; this probe should not decode /help output.
            with (
                mock.patch("torch._inductor.cpp_builder._IS_WINDOWS", True),
                mock.patch(
                    "torch._inductor.cpp_builder.SUBPROCESS_DECODE_ARGS", ("utf-8",)
                ),
                mock.patch(
                    "torch._inductor.cpp_builder.subprocess.run",
                    return_value=completed_process,
                ),
            ):
                self.assertTrue(cpp_builder._is_msvc_cl("cl"))
        finally:
            cpp_builder._is_msvc_cl.cache_clear()


class TestStandaloneInductorCpu(TestCase):
    hw_classification = HardwareClassification.CPU

    @unittest.skipIf(not cpu_vec_isa.pick_vec_isa(), "requires CPU vectorization")
    def test_cpp_prefix_vectorized_bool_mask_cast(self, device):
        cpp_code = """
        #include <torch/csrc/inductor/cpp_prefix.h>
        int main() {
        #if INDUCTOR_USE_VECTOR_TYPES()
          __at_align__ bool in[at::vec::Vectorized<bool>::size()] = {};
          __at_align__ bool out[at::vec::Vectorized<bool>::size()] = {};
          auto mask = at::vec::Vectorized<bool>::loadu(
              in, at::vec::Vectorized<bool>::size());
          auto casted = inductor_vec_mask_cast<float, 1>(mask);
          casted.store(out, at::vec::Vectorized<bool>::size());
        #endif
          return 0;
        }
        """

        _, source_path = write(cpp_code, "cpp")
        cpp_builder = CppBuilder(
            name="test_vectorized_bool_mask_cast",
            sources=source_path,
            output_dir=os.path.dirname(source_path),
            BuildOption=CppTorchOptions(vec_isa=cpu_vec_isa.pick_vec_isa()),
        )
        cpp_builder.build()

    @unittest.skipIf(not cpu_vec_isa.pick_vec_isa(), "requires CPU vectorization")
    def test_cpp_codegen_bool_where_uses_mask_cast_helper(self, device):
        def fn(a):
            b = a > 0
            c = a < 1
            return torch.where(b, c, ~c)

        x = torch.randn(128)
        result, code = run_and_get_code(torch.compile(fn), x)
        self.assertEqual(result, fn(x))
        self.assertIn("inductor_vec_mask_cast<float,1>", "".join(code).replace(" ", ""))


class TestStandaloneInductorDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @config.patch(cpp_wrapper=True)
    def test_compiled_conv_rejects_mixed_input_weight_devices(self, device):
        mod = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1).eval()
        inp = torch.randn(1, 3, 8, 8)
        mod_opt = torch.compile(mod, backend="inductor")

        mod.to(device)
        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            mod_opt(inp)


class TestStandaloneInductorCuda(TestCase):
    hw_classification = HardwareClassification.CUDA

    @mock.patch.dict(
        os.environ,
        {"TORCH_CUDA_ARCH_LIST": "7.0;8.0;8.6;9.0+PTX"},
    )
    def test_aoti_multi_arch_gencode_options(self):
        from torch._inductor.codegen.cuda import compile_utils

        with self.assertLogs(
            "torch._inductor.codegen.cuda.compile_utils", level="WARNING"
        ) as log_ctx:
            self.assertEqual(
                compile_utils._cuda_multi_arch_gencode_options("80"),
                [
                    "arch=compute_80,code=sm_80",
                    "arch=compute_80,code=compute_80",
                    "arch=compute_86,code=sm_86",
                    "arch=compute_90,code=sm_90",
                ],
            )
        self.assertIn("Ignoring TORCH_CUDA_ARCH_LIST entry sm_70", log_ctx.output[0])

    @mock.patch.dict(
        os.environ,
        {"TORCH_CUDA_ARCH_LIST": "9.0;9.0a;10.0"},
    )
    def test_aoti_multi_arch_gencode_options_suffix_arch(self):
        from torch._inductor.codegen.cuda import compile_utils

        self.assertEqual(
            compile_utils._cuda_multi_arch_gencode_options("90a"),
            [
                "arch=compute_90a,code=sm_90a",
                "arch=compute_90a,code=compute_90a",
            ],
        )

    @mock.patch(
        "torch._inductor.codegen.cuda.compile_utils._nvcc_arch_as_compile_option",
        return_value="100a",
    )
    def test_aoti_target_arch_preserves_suffix(self, _):
        from torch._inductor.codegen.cuda import compile_utils

        self.assertEqual(compile_utils._aoti_cuda_target_arch(), "100a")
        with config.patch({"cuda.arch": "90"}):
            self.assertEqual(compile_utils._aoti_cuda_target_arch(), "90a")
        with config.patch({"cuda.arch": "90a"}):
            self.assertEqual(compile_utils._aoti_cuda_target_arch(), "90a")

    def test_is_datacenter_blackwell_arch(self):
        from torch._inductor.codegen.cuda import cuda_env

        def clear_caches():
            cuda_env.get_cuda_arch.cache_clear()
            cuda_env.is_datacenter_blackwell_arch.cache_clear()

        self.addCleanup(clear_caches)
        cases = {
            "90": False,
            "100": True,
            "103": True,
            "110": True,
            "120": False,
            "121": False,
        }
        for arch, expected in cases.items():
            clear_caches()
            with (
                self.subTest(arch=arch),
                config.patch({"cuda.arch": arch}),
                mock.patch("torch.version.hip", None),
            ):
                self.assertEqual(cuda_env.is_datacenter_blackwell_arch(), expected)

        clear_caches()
        with config.patch({"cuda.arch": "110"}), mock.patch("torch.version.hip", "7.0"):
            self.assertFalse(cuda_env.is_datacenter_blackwell_arch())

    @mock.patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "8.0;8.6"})
    @mock.patch(
        "torch._inductor.codegen.cuda.compile_utils._nvcc_arch_as_compile_option",
        return_value="100a",
    )
    def test_aoti_fatbin_command_uses_nvcc_for_extra_archs(self, _):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_cubin = os.path.join(tmp_dir, "kernel.cubin")
            with open(raw_cubin, "wb"):
                pass
            cmd = _cuda_fatbin_command(
                "kernel.ptx",
                "kernel.fatbin",
                raw_cubin,
                "nvcc",
                "fatbinary",
                "80",
            )

        self.assertEqual(
            cmd[:5], ["nvcc", "-fatbin", "kernel.ptx", "-o", "kernel.fatbin"]
        )
        self.assertIn("arch=compute_80,code=sm_80", cmd)
        self.assertIn("arch=compute_86,code=sm_86", cmd)
        self.assertNotIn("arch=compute_100a,code=sm_100a", cmd)

    def test_rocm_multiarch_code_object_uses_O3(self):
        from torch._inductor import rocm_multiarch_utils

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.object(
                rocm_multiarch_utils, "get_rocm_compiler", return_value="clang"
            ),
            mock.patch.object(rocm_multiarch_utils.subprocess, "run") as run,
        ):
            llvm_ir_path = os.path.join(tmp_dir, "kernel.ll")
            with open(llvm_ir_path, "w"):
                pass
            rocm_multiarch_utils.compile_llvm_ir_to_code_object(
                llvm_ir_path, os.path.join(tmp_dir, "kernel.hsaco"), "gfx90a"
            )

        run.assert_called_once()
        # clang defaults to -O0; match the level Triton uses for single-arch kernels.
        self.assertIn("-O3", run.call_args.args[0])

    def _bundle_for_gfx90a_and_gfx942(
        self, failing_archs, kernels=("kernel",), bundler_fails=False
    ):
        # The compiler, the bundler and subprocess.run are mocked; clang fails for
        # failing_archs with output that, like the IR verifier's, alternates a
        # repeated message with the node it is about, and the bundler fails if
        # bundler_fails.
        from torch._inductor import rocm_multiarch_utils

        def run(cmd, **kwargs):
            if bundler_fails and cmd[0] == "bundler":
                raise subprocess.CalledProcessError(1, cmd, stderr="bundler failed\n")
            if any(f"-mcpu={arch}" in cmd for arch in failing_archs):
                stderr = (
                    "bad operand\n!1 = !{}\n" * 3 + "fatal error: Broken module found\n"
                )
                raise subprocess.CalledProcessError(1, cmd, stderr=stderr)
            # clang ends with the output path, the bundler with --output=<path>
            with open(cmd[-1].removeprefix("--output="), "w"):
                pass

        torch._logging.warning_once.cache_clear()
        self.addCleanup(torch._logging.warning_once.cache_clear)
        bundled = []
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.object(
                rocm_multiarch_utils, "get_rocm_compiler", return_value="clang"
            ),
            mock.patch.object(
                rocm_multiarch_utils, "get_rocm_bundler", return_value="bundler"
            ),
            mock.patch.object(rocm_multiarch_utils.subprocess, "run", side_effect=run),
            self.assertLogs(rocm_multiarch_utils.log, "DEBUG") as logs,
        ):
            for kernel in kernels:
                llvm_ir_path = os.path.join(tmp_dir, f"{kernel}.ll")
                with open(llvm_ir_path, "w"):
                    pass
                bundled.append(
                    rocm_multiarch_utils.compile_multiarch_bundle_from_llvm_ir(
                        llvm_ir_path,
                        os.path.join(tmp_dir, f"{kernel}.hsaco"),
                        ["gfx90a", "gfx942"],
                        kernel_name=f"triton_{kernel}",
                    )
                )
        return bundled, logs.output

    def test_rocm_multiarch_warns_once_for_archs_left_out(self):
        bundled, logs = self._bundle_for_gfx90a_and_gfx942(["gfx942"], ("k1", "k2"))

        self.assertEqual(bundled, [True, True])
        (warning,) = [out for out in logs if out.startswith("WARNING:")]
        self.assertIn("could not be compiled for gfx942", warning)
        self.assertNotIn("gfx90a", warning)
        self.assertIn("aot_inductor.multi_arch_kernel_targets", warning)
        self.assertIn(
            "DEBUG:torch._inductor.rocm_multiarch_utils:"
            "Kernel triton_k1 was not compiled for gfx942",
            logs,
        )
        clang_outputs = [out for out in logs if "-mcpu=gfx942" in out]
        self.assertEqual(len(clang_outputs), 2)
        for clang_output in clang_outputs:
            self.assertTrue(clang_output.startswith("DEBUG:"))
            self.assertEqual(clang_output.count("bad operand"), 1)

    def test_rocm_multiarch_raises_clang_error_if_no_arch_compiles(self):
        with self.assertRaisesRegex(
            RuntimeError, "Kernel triton_kernel could not be compiled for any target"
        ) as cm:
            self._bundle_for_gfx90a_and_gfx942(["gfx90a", "gfx942"])

        error = str(cm.exception)
        self.assertIn("-mcpu=gfx90a", error)
        self.assertEqual(error.count("bad operand"), 1)
        self.assertIn("fatal error: Broken module found", error)
        self.assertIsInstance(cm.exception.__cause__, subprocess.CalledProcessError)
        self.assertIn("-mcpu=gfx90a", cm.exception.__cause__.cmd)

    def test_rocm_multiarch_no_warning_if_bundling_fails(self):
        bundled, logs = self._bundle_for_gfx90a_and_gfx942(
            ["gfx942"], bundler_fails=True
        )

        self.assertEqual(bundled, [False])
        self.assertFalse([out for out in logs if out.startswith("WARNING:")])
        (bundler_output,) = [out for out in logs if "bundler failed" in out]
        self.assertTrue(bundler_output.startswith("DEBUG:"))
        self.assertIn("--output=", bundler_output)

    @mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx900,gfx90a,gfx942"})
    # Keeps get_rocm_target_archs() from appending the live GPU arch.
    @mock.patch("torch.cuda.is_available", return_value=False)
    @mock.patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "7.0;8.0;8.6;9.0"})
    @mock.patch(
        "torch._inductor.codegen.cuda.compile_utils._nvcc_arch_as_compile_option",
        return_value="100a",
    )
    def test_aoti_cmake_uses_multi_arch_gencode_flags(
        self, _nvcc_arch, _cuda_available
    ):
        build_option = BuildOptionsBase(compiler="c++")
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmake_path = os.path.join(tmp_dir, "CMakeLists.txt")
            cpp_builder = CppBuilder(
                name="test_compile",
                sources=[],
                output_dir=tmp_dir,
                BuildOption=build_option,
            )
            with config.patch({"cuda.arch": "80"}):
                cpp_builder.save_compile_cmd_to_cmake(cmake_path, "cuda")
            with open(cmake_path) as f:
                cmake_contents = f.read()

        if torch.version.hip is not None:
            from torch._inductor.rocm_multiarch_utils import get_rocm_target_archs

            # ROCm links a prebuilt multi-arch bundle built for get_rocm_target_archs(),
            # so the generated CMake project carries no GPU toolchain.
            self.assertNotIn("enable_language(CUDA)", cmake_contents)
            self.assertNotIn("-gencode", cmake_contents)
            self.assertNotIn("embed_gpu_kernel", cmake_contents)
            self.assertEqual(get_rocm_target_archs(), ["gfx900", "gfx90a", "gfx942"])
        else:
            self.assertNotIn("compute_70", cmake_contents)
            self.assertNotIn("compute_100a", cmake_contents)
            self.assertIn("-gencode arch=compute_80,code=sm_80", cmake_contents)
            self.assertIn("-gencode arch=compute_86,code=sm_86", cmake_contents)
            self.assertIn("-gencode arch=compute_90,code=sm_90", cmake_contents)

    @mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx90a"})
    @mock.patch("torch.cuda.get_arch_list", return_value=["gfx_default"])
    def test_rocm_target_archs_from_config(self, _get_arch_list):
        from torch._inductor.rocm_multiarch_utils import get_rocm_target_archs

        archs = ["gfx942", "gfx950"]
        with config.patch({"aot_inductor.multi_arch_kernel_targets": archs}):
            self.assertEqual(get_rocm_target_archs(), archs)
        with mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": ""}):
            self.assertEqual(get_rocm_target_archs(), ["gfx_default"])

    def test_aoti_save_kernel_recompiles_for_target_arch(self):
        from torch._inductor.runtime.triton_heuristics import (
            CachingAutotuner,
            TritonCompileResult,
        )

        is_rocm = torch.version.hip is not None
        autotuner = object.__new__(CachingAutotuner)
        autotuner.inductor_meta = {"kernel_name": "triton_kernel"}
        autotuner.triton_meta = {}
        autotuner.device_props = types.SimpleNamespace(
            type="hip" if is_rocm else "cuda",
            cc="gfx90a" if is_rocm else 100,
        )

        current_asm = (
            {
                "hsaco": b"current hsaco",
                "amdgcn": "current amdgcn",
                "llir": "current llvm ir",
            }
            if is_rocm
            else {"cubin": b"current cubin", "ptx": "current ptx"}
        )
        current_binary = types.SimpleNamespace(
            metadata=types.SimpleNamespace(name="kernel", num_warps=1, shared=0),
            asm=current_asm,
        )
        target_binary = types.SimpleNamespace(
            metadata=types.SimpleNamespace(name="kernel", num_warps=1, shared=0),
            asm={"cubin": b"target cubin", "ptx": "target ptx"},
        )
        target_result = object.__new__(TritonCompileResult)
        target_result.kernel = target_binary

        launcher = types.SimpleNamespace(
            bin=current_binary,
            config=types.SimpleNamespace(kwargs={}, num_warps=1, num_stages=1),
            def_args=[],
            call_args=[],
            global_scratch=None,
            profile_scratch=None,
        )

        if is_rocm:
            for multi_arch, asm_key, expected_asm_type in (
                (True, "llir", "ll"),
                (False, "amdgcn", "amdgcn"),
            ):
                with (
                    self.subTest(emit_multi_arch_kernel=multi_arch),
                    config.patch({"aot_inductor.emit_multi_arch_kernel": multi_arch}),
                    mock.patch.object(
                        CachingAutotuner, "_precompile_config"
                    ) as precompile_config,
                    mock.patch(
                        "torch._inductor.codecache.CudaKernelParamCache.set"
                    ) as cache_set,
                ):
                    autotuner.save_gpu_kernel("stream", launcher)
                    precompile_config.assert_not_called()
                    _, params, binary, bin_type, asm, asm_type = (
                        cache_set.call_args.args
                    )
                    self.assertIsNone(params["cuda_arch"])
                    self.assertEqual(binary, b"current hsaco")
                    self.assertEqual(bin_type, "hsaco")
                    self.assertEqual(asm, current_asm[asm_key])
                    self.assertEqual(asm_type, expected_asm_type)
            return

        with (
            config.patch(
                {
                    "aot_inductor.emit_multi_arch_kernel": True,
                    "cuda.arch": "90a",
                }
            ),
            mock.patch.object(
                CachingAutotuner,
                "_precompile_config",
                return_value=target_result,
            ) as precompile_config,
            mock.patch(
                "torch._inductor.codecache.CudaKernelParamCache.set"
            ) as cache_set,
        ):
            autotuner.save_gpu_kernel("stream", launcher)

        precompile_config.assert_called_once_with(launcher.config, cc_override=90)
        _, params, cubin, bin_type, asm, asm_type = cache_set.call_args.args
        self.assertEqual(params["cuda_arch"], "90a")
        self.assertEqual(cubin, b"target cubin")
        self.assertEqual(bin_type, "cubin")
        self.assertEqual(asm, "target ptx")
        self.assertEqual(asm_type, "ptx")

        with (
            config.patch(
                {
                    "aot_inductor.emit_multi_arch_kernel": True,
                    "cuda.arch": None,
                }
            ),
            mock.patch(
                "torch._inductor.codegen.cuda.compile_utils._nvcc_arch_as_compile_option",
                return_value="100a",
            ),
            mock.patch.object(
                CachingAutotuner,
                "_precompile_config",
                return_value=target_result,
            ) as precompile_config,
            mock.patch(
                "torch._inductor.codecache.CudaKernelParamCache.set"
            ) as cache_set,
        ):
            autotuner.save_gpu_kernel("stream", launcher)

        precompile_config.assert_not_called()
        _, params, cubin, bin_type, asm, asm_type = cache_set.call_args.args
        self.assertEqual(params["cuda_arch"], "100a")
        self.assertEqual(cubin, b"current cubin")
        self.assertEqual(bin_type, "cubin")
        self.assertEqual(asm, "current ptx")
        self.assertEqual(asm_type, "ptx")

    def test_save_gpu_kernel_static_lds_zeroes_cached_shared_mem(self):
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        shared = 135040

        def hip_asm(static_lds):
            amdgcn = f".amdhsa_group_segment_fixed_size {static_lds}\n"
            return {"hsaco": b"hsaco", "amdgcn": amdgcn}

        cuda_asm = {"cubin": b"cubin", "ptx": "ptx"}
        for device_type, asm, version, is_fbtriton, expected in [
            ("hip", hip_asm(shared), (3, 10), False, 0),
            ("hip", hip_asm(shared), (3, 9), False, shared),
            # fbTriton 3.9 backports static LDS.
            ("hip", hip_asm(shared), (3, 9), True, 0),
            # A gated build whose kernels still use dynamic LDS.
            ("hip", hip_asm(0), (3, 9), True, shared),
            # No listing and no readable code object: the version gate decides.
            ("hip", {"hsaco": b"hsaco"}, (3, 10), False, 0),
            ("hip", hip_asm(shared), (3, 8), True, shared),
            ("cuda", cuda_asm, (3, 10), False, shared),
            ("cuda", cuda_asm, (3, 9), True, shared),
        ]:
            with (
                self.subTest(
                    device_type=device_type,
                    asm=asm,
                    version=version,
                    is_fbtriton=is_fbtriton,
                ),
                mock.patch(
                    "torch._inductor.runtime.static_triton_launcher.get_triton_version",
                    return_value=version,
                ),
                mock.patch(
                    "torch._inductor.runtime.static_triton_launcher.has_fbtriton",
                    return_value=is_fbtriton,
                ),
                mock.patch(
                    "torch._inductor.codecache.CudaKernelParamCache.set"
                ) as cache_set,
            ):
                autotuner = object.__new__(CachingAutotuner)
                autotuner.inductor_meta = {"kernel_name": "triton_kernel"}
                autotuner.triton_meta = {}
                autotuner.device_props = types.SimpleNamespace(
                    type=device_type, cc="gfx90a" if device_type == "hip" else 100
                )
                binary = types.SimpleNamespace(
                    metadata=types.SimpleNamespace(
                        name="kernel", num_warps=1, shared=shared
                    ),
                    asm=dict(asm),
                )
                launcher = types.SimpleNamespace(
                    bin=binary,
                    config=types.SimpleNamespace(kwargs={}, num_warps=1, num_stages=1),
                    def_args=[],
                    call_args=[],
                    global_scratch=None,
                    profile_scratch=None,
                )
                autotuner.save_gpu_kernel("stream", launcher)
                _, params, _, _, _, _ = cache_set.call_args.args
                self.assertEqual(params["shared_mem"], expected)

    def test_rocm_multiarch_sanitizes_alias_scope_domain(self):
        from torch._inductor import rocm_multiarch_utils

        domain = '!1 = !{!"amdg.AsyncOps", i1 false, !"Domain of the async ops"}\n'
        without_flag = '!1 = !{!"amdg.AsyncOps", !"Domain of the async ops"}\n'
        # Not domains that can be rewritten: a scope, a loop property, a
        # domain whose scopes are disjoint and a node whose first operand is
        # a number.
        rest = (
            '!2 = !{!"amdg.AsyncCopies", !1, !"Scope of the async copies"}\n'
            '!3 = !{!"llvm.loop.vectorize.enable", i1 false}\n'
            '!4 = distinct !{!4, i1 true, !"Disjoint scopes"}\n'
            '!5 = !{i32 1, i1 false, !"Not a domain"}\n'
        )
        for reads_flag, expected in [
            (False, without_flag + rest),
            (True, domain + rest),
        ]:
            with (
                self.subTest(reads_flag=reads_flag),
                tempfile.TemporaryDirectory() as tmp_dir,
                mock.patch.object(
                    rocm_multiarch_utils,
                    "_rocm_clang_reads_disjoint_flag",
                    return_value=reads_flag,
                ),
            ):
                llvm_ir_path = os.path.join(tmp_dir, "kernel.ll")
                with open(llvm_ir_path, "w") as f:
                    f.write(domain + rest)
                sanitized = rocm_multiarch_utils._sanitize_llvm_ir_for_rocm(
                    llvm_ir_path
                )
                with open(sanitized) as f:
                    self.assertEqual(f.read(), expected)

        # IR as the pinned Triton emits it is left alone, without running clang.
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.object(
                rocm_multiarch_utils, "_rocm_clang_reads_disjoint_flag"
            ) as reads_flag,
        ):
            llvm_ir_path = os.path.join(tmp_dir, "kernel.ll")
            with open(llvm_ir_path, "w") as f:
                f.write(without_flag + rest)
            self.assertEqual(
                rocm_multiarch_utils._sanitize_llvm_ir_for_rocm(llvm_ir_path),
                llvm_ir_path,
            )
            reads_flag.assert_not_called()


instantiate_device_type_tests(TestStandaloneInductorCpu, globals(), only_for="cpu")
instantiate_device_type_tests(
    TestStandaloneInductorDevice, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    if HAS_CPU:
        run_tests()
