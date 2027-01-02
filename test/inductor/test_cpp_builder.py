# Owner(s): ["module: inductor", "oncall: cpu inductor"]

import ntpath
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import torch
from torch._dynamo.device_interface import (
    device_interfaces,
    DeviceInterface,
    register_interface_for_device,
)
from torch._inductor import cpp_builder
from torch._inductor.cpp_builder import get_cpp_torch_device_options
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    subtest,
)


THEROCK_ROCM_HOME = "C:/site-packages/_rocm_sdk_core"
THEROCK_CLANG_CL_CANDIDATE = os.path.join(
    THEROCK_ROCM_HOME, "lib", "llvm", "bin", "clang-cl.exe"
)
THEROCK_CLANG_CL_WINDOWS = ntpath.join(
    THEROCK_ROCM_HOME, "lib", "llvm", "bin", "clang-cl.exe"
)
THEROCK_CLANG_CL = THEROCK_CLANG_CL_WINDOWS.replace("\\", "/")


class TestGetRocmClangClWindows(TestCase):
    def setUp(self):
        super().setUp()
        cpp_builder._get_rocm_clang_cl_windows.cache_clear()

    def tearDown(self):
        cpp_builder._get_rocm_clang_cl_windows.cache_clear()
        super().tearDown()

    def test_uses_rocm_home_clang_cl_when_present(self):
        with (
            mock.patch("torch.utils.cpp_extension.ROCM_HOME", THEROCK_ROCM_HOME),
            mock.patch.object(
                cpp_builder.os.path,
                "exists",
                side_effect=lambda path: path == THEROCK_CLANG_CL_CANDIDATE,
            ) as exists,
        ):
            compiler = cpp_builder._get_rocm_clang_cl_windows()

        self.assertEqual(compiler, THEROCK_CLANG_CL_CANDIDATE)
        exists.assert_called_once_with(THEROCK_CLANG_CL_CANDIDATE)

    def test_warns_and_falls_back_when_clang_cl_is_missing(self):
        with (
            mock.patch("torch.utils.cpp_extension.ROCM_HOME", THEROCK_ROCM_HOME),
            mock.patch.object(cpp_builder.os.path, "exists", return_value=False),
            self.assertLogs(cpp_builder.log, level="WARNING") as logs,
        ):
            compiler = cpp_builder._get_rocm_clang_cl_windows()

        self.assertEqual(compiler, "clang-cl")
        self.assertTrue(any(THEROCK_CLANG_CL_CANDIDATE in line for line in logs.output))

    def test_warns_and_falls_back_when_rocm_home_is_unset(self):
        with (
            mock.patch("torch.utils.cpp_extension.ROCM_HOME", None),
            self.assertLogs(cpp_builder.log, level="WARNING") as logs,
        ):
            compiler = cpp_builder._get_rocm_clang_cl_windows()

        self.assertEqual(compiler, "clang-cl")
        self.assertTrue(any("ROCM_HOME is not set" in line for line in logs.output))


@instantiate_parametrized_tests
class TestGetCppCompilerWindows(TestCase):
    @parametrize(
        "hip,device_type,cxx,expected,uses_rocm_default",
        [
            subtest(
                ("7.14.0", "cuda", None, THEROCK_CLANG_CL, True),
                name="rocm_cuda_default",
            ),
            subtest(
                ("7.14.0", "cuda:0", None, THEROCK_CLANG_CL, True),
                name="rocm_indexed_cuda_default",
            ),
            subtest(
                ("7.14.0", "cpu", None, THEROCK_CLANG_CL, True),
                name="rocm_cpu_default",
            ),
            subtest(
                ("7.14.0", None, None, THEROCK_CLANG_CL, True),
                name="rocm_no_device_default",
            ),
            subtest(
                (None, "cuda", None, "cl", False),
                name="non_rocm_default",
            ),
            subtest(
                ("7.14.0", "cuda", "my-clang-cl", "my-clang-cl", False),
                name="rocm_cxx_override",
            ),
            subtest(
                (None, None, "icx", "icx", False),
                name="non_rocm_cxx_override",
            ),
        ],
    )
    def test_compiler_selection(
        self, hip, device_type, cxx, expected, uses_rocm_default
    ):
        env = dict(os.environ)
        env.pop("CXX", None)
        if cxx is not None:
            env["CXX"] = cxx

        with (
            mock.patch.object(cpp_builder, "_IS_WINDOWS", True),
            mock.patch.object(torch._utils, "IS_WINDOWS", True),
            mock.patch.object(cpp_builder.os, "sep", "\\"),
            mock.patch.object(torch.version, "hip", hip),
            mock.patch.object(cpp_builder, "check_compiler_exist_windows"),
            mock.patch.object(cpp_builder, "check_msvc_cl_language_id") as lang_check,
            mock.patch.object(
                cpp_builder,
                "_get_rocm_clang_cl_windows",
                return_value=THEROCK_CLANG_CL_WINDOWS,
            ) as rocm_compiler,
            mock.patch.dict(os.environ, env, clear=True),
        ):
            compiler = cpp_builder.get_cpp_compiler(device_type=device_type)

        self.assertEqual(compiler, expected)
        lang_check.assert_called_once_with(expected)
        if uses_rocm_default:
            rocm_compiler.assert_called_once_with()
        else:
            rocm_compiler.assert_not_called()

    def test_rejects_invalid_device(self):
        with (
            mock.patch.object(cpp_builder, "_IS_WINDOWS", True),
            mock.patch.object(torch.version, "hip", "7.14.0"),
            mock.patch.object(
                cpp_builder,
                "_get_rocm_clang_cl_windows",
                return_value=THEROCK_CLANG_CL_WINDOWS,
            ),
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaises(RuntimeError),
        ):
            cpp_builder.get_cpp_compiler(device_type="cuda:invalid")


class TestMsvcLanguageCheck(TestCase):
    def tearDown(self):
        cpp_builder._is_msvc_cl.cache_clear()
        cpp_builder.check_msvc_cl_language_id.cache_clear()
        super().tearDown()

    def test_clang_cl_skips_msvc_language_pack_check(self):
        result = mock.Mock(stdout=b"OVERVIEW: clang LLVM compiler\n")
        with (
            mock.patch.object(cpp_builder, "_IS_WINDOWS", True),
            mock.patch.object(cpp_builder.subprocess, "run", return_value=result),
            mock.patch.object(cpp_builder, "WinPeFileVersionInfo") as version_info,
        ):
            cpp_builder._is_msvc_cl.cache_clear()
            cpp_builder.check_msvc_cl_language_id.cache_clear()
            cpp_builder.check_msvc_cl_language_id("clang-cl.exe")

        version_info.assert_not_called()


class TestLinuxAarch64ArchFlag(TestCase):
    def setUp(self):
        super().setUp()
        cpp_builder._get_linux_aarch64_cpu_flags.cache_clear()
        cpp_builder._get_linux_aarch64_arch_cflags.cache_clear()

    def tearDown(self):
        cpp_builder._get_linux_aarch64_cpu_flags.cache_clear()
        cpp_builder._get_linux_aarch64_arch_cflags.cache_clear()
        super().tearDown()

    def _arch_cflags(self, capabilities, *, is_gcc=True, gcc_major=15):
        with (
            mock.patch("sys.platform", "linux"),
            mock.patch("platform.machine", return_value="aarch64"),
            mock.patch(
                "torch.cpu.get_capabilities",
                return_value=dict.fromkeys(capabilities, True),
            ),
            mock.patch.object(cpp_builder, "_is_gcc", return_value=is_gcc),
            mock.patch.object(
                cpp_builder,
                "_is_gcc_version_less_than",
                side_effect=lambda cpp_compiler, major: is_gcc and gcc_major < major,
            ),
        ):
            return cpp_builder._get_linux_aarch64_arch_cflags("g++")

    def test_gcc15_sme_without_sve2_spells_out_detected_extensions(self):
        # Apple M4 as seen from a Linux VM: SME and SME2, no SVE.
        capabilities = ["bf16", "sme", "sme2", "dot", "fp16_arith", "fhm", "i8mm"]
        self.assertEqual(
            self._arch_cflags(capabilities),
            ["march=armv8.2-a+dotprod+fp16+fp16fml+bf16+i8mm", "mtune=native"],
        )

    def test_gcc15_sme_without_sve2_omits_undetected_extensions(self):
        self.assertEqual(
            self._arch_cflags(["sme", "dot"]),
            ["march=armv8.2-a+dotprod", "mtune=native"],
        )

    def test_gcc14_and_gcc16_sme_without_sve2_keep_native(self):
        # GCC 14 does not enable SME under -march=native, and GCC 16 supports
        # SME without SVE2.
        capabilities = ["bf16", "sme", "sme2", "dot", "i8mm"]
        for gcc_major in (14, 16):
            with self.subTest(gcc_major=gcc_major):
                cpp_builder._get_linux_aarch64_arch_cflags.cache_clear()
                self.assertEqual(
                    self._arch_cflags(capabilities, gcc_major=gcc_major),
                    ["march=native"],
                )

    def test_gcc15_sme_with_sve2_keeps_native(self):
        capabilities = ["bf16", "sve", "sve2", "sme", "dot", "i8mm"]
        self.assertEqual(self._arch_cflags(capabilities), ["march=native"])

    def test_gcc15_without_sme_keeps_native(self):
        self.assertEqual(self._arch_cflags(["bf16", "dot", "i8mm"]), ["march=native"])

    def test_clang_sme_without_sve2_keeps_native(self):
        capabilities = ["bf16", "sme", "dot", "i8mm"]
        self.assertEqual(
            self._arch_cflags(capabilities, is_gcc=False), ["march=native"]
        )


class TestCppTorchDeviceOptionsCompiler(TestCase):
    class StopAfterSuperCall(Exception):
        pass

    def test_resolves_default_compiler_for_device(self):
        with (
            mock.patch.object(
                cpp_builder, "get_cpp_compiler", return_value=THEROCK_CLANG_CL
            ) as get_compiler,
            mock.patch.object(
                cpp_builder.CppTorchOptions,
                "__init__",
                side_effect=self.StopAfterSuperCall,
            ) as init,
            self.assertRaises(self.StopAfterSuperCall),
        ):
            cpp_builder.CppTorchDeviceOptions(device_type="cuda")

        get_compiler.assert_called_once_with(device_type="cuda")
        self.assertEqual(init.call_args.kwargs["compiler"], THEROCK_CLANG_CL)

    def test_preserves_explicit_compiler(self):
        with (
            mock.patch.object(cpp_builder, "get_cpp_compiler") as get_compiler,
            mock.patch.object(
                cpp_builder.CppTorchOptions,
                "__init__",
                side_effect=self.StopAfterSuperCall,
            ) as init,
            self.assertRaises(self.StopAfterSuperCall),
        ):
            cpp_builder.CppTorchDeviceOptions(
                device_type="cuda", compiler="custom-clang-cl"
            )

        get_compiler.assert_not_called()
        self.assertEqual(init.call_args.kwargs["compiler"], "custom-clang-cl")

    def test_normalizes_before_validation(self):
        with (
            mock.patch.object(cpp_builder, "_validate_cpp_stdlib") as validate,
            mock.patch.object(cpp_builder, "get_cpp_compiler") as get_compiler,
            mock.patch.object(
                cpp_builder.CppTorchOptions,
                "__init__",
                side_effect=self.StopAfterSuperCall,
            ),
            self.assertRaises(self.StopAfterSuperCall),
        ):
            cpp_builder.CppTorchDeviceOptions(device_type="cpu:0")

        validate.assert_called_once_with("libstdc++", "cpu", False)
        get_compiler.assert_called_once_with(device_type="cpu")


@instantiate_parametrized_tests
class TestGetCppTorchDeviceOptionsWindows(TestCase):
    @parametrize("device_type", ["cuda", "cuda:0"])
    def test_rocm_link_libtorch_links_amdhip64(self, device_type):
        with (
            mock.patch.object(cpp_builder, "_IS_WINDOWS", True),
            mock.patch.object(torch.version, "hip", "7.14.0"),
            mock.patch.object(cpp_builder.config.aot_inductor, "link_libtorch", True),
            mock.patch.dict(cpp_builder.config.__dict__, {"is_fbcode": lambda: False}),
            mock.patch(
                "torch.utils.cpp_extension.include_paths", return_value=[]
            ) as include_paths,
            mock.patch(
                "torch.utils.cpp_extension.library_paths", return_value=[]
            ) as library_paths,
        ):
            (
                definitions,
                _include_dirs,
                _cflags,
                _ldflags,
                _libraries_dirs,
                libraries,
                _passthrough_args,
            ) = cpp_builder.get_cpp_torch_device_options(device_type)

        include_paths.assert_called_once_with("cuda", False)
        library_paths.assert_called_once_with(
            "cuda", torch_include_dirs=True, cross_target_platform=None
        )
        self.assertIn(" USE_ROCM", definitions)
        self.assertIn("torch_hip", libraries)
        self.assertIn("amdhip64", libraries)


class TestCppBuilder(TestCase):
    def test_device_interface_cpp_options(self) -> None:
        class MockDeviceInterface(DeviceInterface):
            @staticmethod
            def get_cpp_device_options(aot_mode, compile_only):
                self.assertFalse(aot_mode)
                self.assertFalse(compile_only)
                return (
                    ["USE_MOCK"],
                    ["/mock/include"],
                    ["mock_cflag"],
                    ["mock_ldflag"],
                    ["/mock/lib"],
                    ["mocklib"],
                    ["-DMOCK_PASSTHROUGH"],
                )

        self.addCleanup(device_interfaces.pop, "mock", None)
        register_interface_for_device("mock", MockDeviceInterface)
        result = get_cpp_torch_device_options("mock", False, False)
        self.assertEqual(
            result,
            (
                ["USE_MOCK"],
                ["/mock/include"],
                ["mock_cflag"],
                ["mock_ldflag"],
                ["/mock/lib"],
                ["mocklib"],
                ["-DMOCK_PASSTHROUGH"],
            ),
        )

    def test_device_interface_without_cpp_options_uses_default_options(self) -> None:
        class MockDeviceInterface(DeviceInterface):
            pass

        self.addCleanup(device_interfaces.pop, "mock_no_options", None)
        register_interface_for_device("mock_no_options", MockDeviceInterface)
        result = get_cpp_torch_device_options("mock_no_options", False, False)
        definitions, _inc, cflags, _ld, _libdirs, libraries, passthrough = result
        self.assertEqual(definitions, [])
        self.assertEqual(cflags, [])
        self.assertEqual(libraries, [])
        self.assertEqual(passthrough, [])

    @unittest.skipUnless(IS_LINUX, "--as-needed is an ELF linker flag")
    def test_libtorch_free_aot_link_drops_unused_libraries(self) -> None:
        # Ubuntu's GCC links as needed by default, so the built library cannot
        # show a lost flag there. Check the link command and the CMake project.
        def builder(
            aot_mode: bool, link_libtorch: bool, device_type: str = "cpu"
        ) -> cpp_builder.CppBuilder:
            with mock.patch.object(
                cpp_builder.config.aot_inductor, "link_libtorch", link_libtorch
            ):
                options = cpp_builder.CppTorchDeviceOptions(
                    device_type=device_type, aot_mode=aot_mode
                )
            return cpp_builder.CppBuilder("model", "model.cpp", options)

        libtorch_free = builder(aot_mode=True, link_libtorch=False)
        args = libtorch_free.get_command_line().split()
        # The linker applies the flag only to libraries listed after it.
        first_library = next(
            (i for i, arg in enumerate(args) if arg.startswith("-l")), len(args)
        )
        self.assertLess(args.index("-Wl,--as-needed"), first_library)

        with tempfile.NamedTemporaryFile("r", suffix=".txt") as cmake_file:
            libtorch_free.save_link_cmd_to_cmake(cmake_file.name)
            self.assertIn(" -Wl,--as-needed ", cmake_file.read())

        for aot_mode, link_libtorch in ((False, False), (True, True)):
            command = builder(aot_mode, link_libtorch).get_command_line()
            self.assertNotIn("--as-needed", command)

        # A device that supplies its own options still gets OpenMP.
        class MockDeviceInterface(DeviceInterface):
            @staticmethod
            def get_cpp_device_options(aot_mode, compile_only):
                return ([], [], [], [], [], [], [])

        self.addCleanup(device_interfaces.pop, "mock_own_options", None)
        register_interface_for_device("mock_own_options", MockDeviceInterface)
        command = builder(True, False, "mock_own_options").get_command_line()
        self.assertIn("-Wl,--as-needed", command.split())

    def test_run_compile_cmd_passes_environment_snapshot(self) -> None:
        with (
            mock.patch.dict(os.environ, {"PATH": "/mock/bin"}),
            mock.patch.object(cpp_builder.subprocess, "run") as run,
        ):
            cpp_builder._run_compile_cmd("g++ -c x.cpp", "/tmp")
        env = run.call_args.kwargs["env"]
        self.assertIsInstance(env, dict)
        self.assertEqual(env["PATH"], "/mock/bin")

    @unittest.skipUnless(IS_LINUX, "relative-path (remote) builds are Linux only")
    def test_build_fbcode_re_replaces_output_atomically(self) -> None:
        # Concurrent compiles of the same code share the cached output path, so a
        # reader must find the previous output or the new one, never no file.
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "kernel.cpp")
            with open(src, "w") as f:
                f.write("int answer() { return 42; }\n")
            options = cpp_builder.CppOptions(compile_only=True, use_relative_path=True)
            builder = cpp_builder.CppBuilder("kernel", src, options, output_dir=tmp)
            output = builder.get_target_file_path()
            with open(output, "wb") as f:
                f.write(b"previous build")

            def remote_build(command, cwd, output_name, exception_class):
                subprocess.check_output(command, cwd=cwd)
                return os.path.join(cwd, output_name)

            seen = []
            copy = shutil.copy

            def copy_and_read_output(src, dst):
                # What a concurrent reader of the output sees while files are copied.
                if os.path.exists(output):
                    with open(output, "rb") as f:
                        seen.append(f.read())
                else:
                    seen.append(None)
                return copy(src, dst)

            # The build copies torch's headers, which this source doesn't need and
            # an editable install keeps elsewhere.
            fake_torch = os.path.join(tmp, "torch")
            os.makedirs(os.path.join(fake_torch, "include"))
            with (
                mock.patch.object(
                    cpp_builder, "_run_build_command", remote_build, create=True
                ),
                mock.patch.object(cpp_builder, "_TORCH_PATH", fake_torch),
                mock.patch.object(cpp_builder.shutil, "copy", copy_and_read_output),
            ):
                builder.build()

            self.assertTrue(seen)
            self.assertEqual(seen, [b"previous build"] * len(seen))
            with open(output, "rb") as f:
                self.assertTrue(f.read().startswith(b"\x7fELF"))
            self.assertEqual(oct(os.stat(output).st_mode & 0o777), oct(0o644))
            self.assertEqual(
                sorted(os.listdir(tmp)), ["kernel.cpp", "kernel.o", "torch"]
            )

    def test_extra_cflags_and_ldflags(self) -> None:
        def command(compile_only: bool) -> str:
            options = cpp_builder.CppOptions(compile_only=compile_only)
            return cpp_builder.CppBuilder(
                "model", "model.cpp", options
            ).get_command_line()

        with cpp_builder.config.patch(
            {
                "cpp.extra_cflags": ["-mllvm", "-a=1", "-mllvm", "-b=2"],
                "cpp.extra_ldflags": ["-Wl,-mllvm,-c=3"],
            }
        ):
            with mock.patch.object(cpp_builder, "_IS_LINUX", True):
                compile_command = command(compile_only=True)
                link_command = command(compile_only=False)
            with mock.patch.object(cpp_builder, "_IS_LINUX", False):
                other_platform_command = command(compile_only=False)
        # A repeated flag such as -mllvm stays next to its value.
        self.assertIn(" -mllvm -a=1 -mllvm -b=2 ", compile_command)
        self.assertIn(" -mllvm -a=1 -mllvm -b=2 ", link_command)
        self.assertNotIn("-c=3", compile_command)
        self.assertIn(" -Wl,-mllvm,-c=3 ", link_command)
        # Linux only.
        self.assertNotIn("-a=1", other_platform_command)
        self.assertNotIn("-c=3", other_platform_command)

    @unittest.skipUnless(
        IS_LINUX and all(shutil.which(t) for t in ("ld", "objcopy", "nm")),
        "requires GNU ld, objcopy and nm",
    )
    def test_convert_cubin_to_obj_kernels_sharing_a_cubin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cubin = os.path.join(tmp, "shared.cubin")
            with open(cubin, "wb") as f:
                f.write(bytes(range(64)))
            kernels = ("kernel_a", "kernel_b")
            objs = [
                cpp_builder.convert_cubin_to_obj(cubin, k, "ld", "objcopy")
                for k in kernels
            ]
            linked = os.path.join(tmp, "linked.o")
            subprocess.run(["ld", "-r", "-o", linked, *objs], check=True)
            symbols = subprocess.check_output(["nm", linked], text=True)
        for kernel in kernels:
            for suffix in ("start", "end", "size"):
                self.assertIn(f"__{kernel}_{suffix}", symbols)


if __name__ == "__main__":
    run_tests()
