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
from torch._inductor import cpp_builder, utils as inductor_utils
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


@instantiate_parametrized_tests
class TestGetCppTorchDeviceOptionsRocmGfx1250(TestCase):
    def _get_rocm_defs(
        self,
        *,
        hip: str | None = "7.0.0",
        aot_mode: bool = True,
        emit_multi_arch: bool = False,
        multi_arch_targets: list[str] | None = None,
        env_rocm_arch: str = "",
        arch_list: list[str] | None = None,
        is_available: bool = True,
        gcn_arch: str | None = "gfx1250",
        props_side_effect: Exception | None = None,
    ) -> tuple[list[str], mock.MagicMock]:
        props_kwargs: dict[str, object] = (
            {"side_effect": props_side_effect}
            if props_side_effect is not None
            else {"return_value": mock.Mock(gcnArchName=gcn_arch)}
        )
        env_patch = {"PYTORCH_ROCM_ARCH": env_rocm_arch}
        inductor_utils.rocm_gfx_arch.cache_clear()
        inductor_utils._rocm_native_device_arch_name.cache_clear()
        try:
            with (
                mock.patch.object(torch.version, "hip", hip),
                mock.patch.object(
                    cpp_builder.config.aot_inductor,
                    "emit_multi_arch_kernel",
                    emit_multi_arch,
                ),
                mock.patch.object(
                    cpp_builder.config.aot_inductor,
                    "multi_arch_kernel_targets",
                    multi_arch_targets or [],
                ),
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(
                    torch.cuda, "get_arch_list", return_value=arch_list or []
                ),
                mock.patch.object(
                    torch.cuda, "is_available", return_value=is_available
                ),
                mock.patch.object(torch.cuda, "device_count", return_value=1),
                mock.patch.object(
                    torch.cuda, "get_device_properties", **props_kwargs
                ) as get_props,
                mock.patch("torch.utils.cpp_extension.include_paths", return_value=[]),
                mock.patch("torch.utils.cpp_extension.library_paths", return_value=[]),
            ):
                definitions, *_ = get_cpp_torch_device_options(
                    "cuda", aot_mode=aot_mode
                )
        finally:
            inductor_utils.rocm_gfx_arch.cache_clear()
            inductor_utils._rocm_native_device_arch_name.cache_clear()
        return definitions, get_props

    @parametrize(
        "kwargs,expect_define,expect_probe",
        [
            subtest(
                ({"aot_mode": False, "gcn_arch": "gfx1250"}, False, False),
                name="non_aot_skips_define_and_probe",
            ),
            subtest(
                (
                    {"gcn_arch": "gfx1250:sramecc+:xnack-"},
                    True,
                    True,
                ),
                name="single_arch_local_gfx1250",
            ),
            subtest(
                ({"gcn_arch": "gfx1250-strict"}, True, True),
                name="single_arch_local_gfx1250_strict",
            ),
            subtest(
                (
                    {"env_rocm_arch": "gfx942", "gcn_arch": "gfx1250"},
                    True,
                    True,
                ),
                name="single_arch_ignores_env_on_gfx1250_host",
            ),
            subtest(
                (
                    {"env_rocm_arch": "gfx1250", "gcn_arch": "gfx950"},
                    False,
                    True,
                ),
                name="single_arch_ignores_env_on_gfx950_host",
            ),
            subtest(
                (
                    {
                        "emit_multi_arch": True,
                        "multi_arch_targets": ["gfx950", "gfx1250"],
                        "is_available": False,
                    },
                    True,
                    False,
                ),
                name="multi_arch_targets_gfx1250_without_gpu",
            ),
            subtest(
                (
                    {
                        "emit_multi_arch": True,
                        "multi_arch_targets": ["gfx950"],
                        "env_rocm_arch": "gfx1250",
                        "gcn_arch": "gfx1250",
                    },
                    False,
                    False,
                ),
                name="multi_arch_targets_precedence_over_env_and_host",
            ),
            subtest(
                (
                    {
                        "emit_multi_arch": True,
                        "env_rocm_arch": "gfx942;gfx1250:sramecc+",
                        "is_available": False,
                    },
                    True,
                    False,
                ),
                name="multi_arch_env_gfx1250_without_gpu",
            ),
            subtest(
                (
                    {
                        "emit_multi_arch": True,
                        "arch_list": ["gfx942", "gfx1250"],
                        "is_available": False,
                    },
                    True,
                    False,
                ),
                name="multi_arch_fallback_arch_list_gfx1250",
            ),
            subtest(
                (
                    {
                        "emit_multi_arch": True,
                        "arch_list": ["gfx942", "gfx950"],
                        "is_available": False,
                    },
                    False,
                    False,
                ),
                name="multi_arch_fallback_arch_list_non_gfx1250",
            ),
            subtest(
                ({"gcn_arch": "gfx950:sramecc+:xnack-"}, False, True),
                name="single_arch_local_gfx950_untouched",
            ),
            subtest(
                ({"gcn_arch": None}, False, True),
                name="single_arch_none_gcn_arch_skips_define",
            ),
            subtest(
                ({"is_available": False}, False, False),
                name="single_arch_unavailable_gpu",
            ),
            subtest(
                ({"hip": None, "gcn_arch": "gfx1250"}, False, False),
                name="cuda_non_rocm_untouched",
            ),
        ],
    )
    def test_aoti_rocm_gfx1250_definition_gating(
        self,
        kwargs: dict[str, object],
        expect_define: bool,
        expect_probe: bool,
    ) -> None:
        definitions, get_props = self._get_rocm_defs(**kwargs)
        if expect_define:
            self.assertIn(" AOTI_ROCM_GFX1250", definitions)
        else:
            self.assertNotIn(" AOTI_ROCM_GFX1250", definitions)

        if expect_probe:
            get_props.assert_called_once()
        else:
            get_props.assert_not_called()

    def test_aoti_rocm_gfx1250_probe_exception_skips_define_and_logs(self) -> None:
        err = RuntimeError("Cannot re-initialize CUDA in forked subprocess")
        with self.assertLogs(cpp_builder.log, level="DEBUG") as cm:
            definitions, get_props = self._get_rocm_defs(props_side_effect=err)
        self.assertNotIn(" AOTI_ROCM_GFX1250", definitions)
        get_props.assert_called_once()
        self.assertTrue(
            any("AOTI_ROCM_GFX1250" in line for line in cm.output), cm.output
        )

    @unittest.skipUnless(IS_LINUX, "Linux C++ preprocessor check")
    def test_model_base_header_resolves_aoti_const_alignment(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.skipTest("No C++ compiler found on PATH")
        candidates = [
            os.path.join(
                cpp_builder._TORCH_PATH,
                "csrc",
                "inductor",
                "aoti_runtime",
                "model_base.h",
            ),
            os.path.join(
                cpp_builder._TORCH_PATH,
                "include",
                "torch",
                "csrc",
                "inductor",
                "aoti_runtime",
                "model_base.h",
            ),
        ]
        header_path = next((p for p in candidates if os.path.isfile(p)), None)
        if header_path is None:
            self.skipTest("model_base.h not found beside torch package")

        with open(header_path, encoding="utf-8") as f:
            header_text = f.read()
        start = header_text.index("#if !defined(AOTI_CONST_ALIGNMENT)")
        end_marker = 'AOTI_CONST_ALIGNMENT must be a power of two >= 64");'
        end = header_text.index(end_marker, start) + len(end_marker)
        snippet = header_text[start:end] + "\n"
        # Strip sanitizer preloads so external compiler processes do not leak-check.
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LD_PRELOAD", "ASAN_OPTIONS", "LSAN_OPTIONS")
        }

        for flags, expected in (
            (["-DUSE_ROCM", "-DAOTI_ROCM_GFX1250"], "#define AOTI_CONST_ALIGNMENT 256"),
            (["-DUSE_ROCM"], "#define AOTI_CONST_ALIGNMENT 64"),
            (["-DUSE_CUDA"], "#define AOTI_CONST_ALIGNMENT 64"),
            (["-DAOTI_CONST_ALIGNMENT=128"], "#define AOTI_CONST_ALIGNMENT 128"),
        ):
            proc = subprocess.run(
                [compiler, "-x", "c++", "-E", "-dM", *flags, "-"],
                input=snippet,
                text=True,
                capture_output=True,
                check=True,
                env=clean_env,
            )
            self.assertIn(expected, proc.stdout.splitlines())

        ok = subprocess.run(
            [
                compiler,
                "-x",
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                "-DAOTI_CONST_ALIGNMENT=128",
                "-",
            ],
            input=snippet,
            text=True,
            capture_output=True,
            env=clean_env,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)

        bad = subprocess.run(
            [
                compiler,
                "-x",
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                "-DAOTI_CONST_ALIGNMENT=96",
                "-",
            ],
            input=snippet,
            text=True,
            capture_output=True,
            env=clean_env,
        )
        self.assertNotEqual(bad.returncode, 0)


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
