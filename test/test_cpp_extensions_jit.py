# Owner(s): ["module: cpp-extensions"]

import glob
import locale
import os
import random
import re
import shutil
import string
import subprocess
import sys
import sysconfig
import tempfile
import threading
import unittest
import warnings
from unittest import mock

import torch
import torch.multiprocessing as mp
import torch.testing._internal.common_utils as common
import torch.utils.cpp_extension
from torch.testing._internal.common_cuda import TEST_CUDA, TEST_CUDNN
from torch.testing._internal.common_utils import (
    gradcheck,
    HardwareClassification,
    TEST_XPU,
)
from torch.utils.cpp_extension import (
    _get_cuda_arch_flags,
    _get_rocm_dlink_link_flags,
    _TORCH_PATH,
    check_compiler_is_gcc,
    COMMON_MSVC_FLAGS,
    CUDA_HOME,
    get_cxx_compiler,
    remove_extension_h_precompiler_headers,
    ROCM_HOME,
)


# define TEST_ROCM before changing TEST_CUDA
TEST_ROCM = TEST_CUDA and torch.version.hip is not None and ROCM_HOME is not None
TEST_CUDA = TEST_CUDA and CUDA_HOME is not None
TEST_MPS = torch.backends.mps.is_available()
IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")
# setuptools always supplies these on the MSVC path; a bare `cl -c` is missing /EHsc.
# /Brepro keeps MSVC from stamping the compile time into each .obj, so the tests
# that compare a rebuilt object byte for byte do not depend on the clock.
BASE_CFLAGS = COMMON_MSVC_FLAGS + ["/Brepro"] if IS_WINDOWS else []


class TestCppExtensionImport(common.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_cython_not_loaded_with_import_cpp_extension(self):
        script = """
import importlib.util
import inspect
import pathlib
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmpdir:
    root = pathlib.Path(tmpdir)
    (root / "Cython" / "Distutils").mkdir(parents=True)
    (root / "Cython" / "Compiler").mkdir(parents=True)
    (root / "Cython" / "__init__.py").write_text("")
    (root / "Cython" / "Distutils" / "__init__.py").write_text("")
    (root / "Cython" / "Compiler" / "__init__.py").write_text("")
    (root / "Cython" / "Compiler" / "Main.py").write_text("")
    (root / "Cython" / "Distutils" / "build_ext.py").write_text(
        "from distutils.command.build_ext import build_ext\\n"
    )

    sys.path.insert(0, tmpdir)
    assert importlib.util.find_spec("Cython") is not None  # noqa: S101
    import torch.utils.cpp_extension

    cython_modules = sorted(
        name for name in sys.modules
        if name == "Cython" or name.startswith("Cython.")
    )
    assert not cython_modules, cython_modules  # noqa: S101
    build_extension_cls = torch.utils.cpp_extension.BuildExtension
    assert isinstance(build_extension_cls, type)  # noqa: S101
    assert build_extension_cls is torch.utils.cpp_extension.BuildExtension  # noqa: S101
    build_extension_source = inspect.getsource(build_extension_cls)
    assert "def build_extensions" in build_extension_source  # noqa: S101
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipIf(IS_WINDOWS, "ROCM_HOME=/usr is a Linux distro layout")
    def test_hip_include_paths_skip_usr_include(self):
        # An explicit -isystem /usr/include breaks libstdc++'s #include_next (#202007).
        with (
            mock.patch("torch.utils.cpp_extension.IS_HIP_EXTENSION", True),
            mock.patch("torch.utils.cpp_extension.ROCM_HOME", "/usr"),
        ):
            paths = torch.utils.cpp_extension.include_paths("cuda")
        self.assertNotIn("/usr/include", paths)


class _TestCppExtensionJITBase(common.TestCase):
    """Shared set up and tear down functions for device-specific test classes
    that test just-in-time cpp extensions. Don't confuse this with the PyTorch JIT
    (aka TorchScript).
    """

    old_working_dir: str

    def setUp(self):
        super().setUp()
        # cpp extensions use relative paths. Those paths are relative to
        # this file, so we'll change the working directory temporarily
        self.old_working_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.abspath(__file__)))

    def tearDown(self):
        super().tearDown()
        # return the working directory (see setUp)
        os.chdir(self.old_working_dir)

    @classmethod
    def setUpClass(cls):
        torch.testing._internal.common_utils.remove_cpp_extensions_build_root()

    @classmethod
    def tearDownClass(cls):
        torch.testing._internal.common_utils.remove_cpp_extensions_build_root()


# There's only one test that runs gradcheck, run slow mode manually
@torch.testing._internal.common_utils.markDynamoStrictTest
@common.instantiate_parametrized_tests
class TestCppExtensionJIT(_TestCppExtensionJITBase):
    hw_classification = HardwareClassification.GENERIC

    def test_jit_compile_extension(self):
        module = torch.utils.cpp_extension.load(
            name="jit_extension",
            sources=[
                "cpp_extensions/jit_extension.cpp",
                "cpp_extensions/jit_extension2.cpp",
            ],
            extra_include_paths=[
                "cpp_extensions",
                "path / with spaces in it",
                "path with quote'",
            ],
            extra_cflags=["-g"],
            verbose=True,
        )
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        z = module.tanh_add(x, y)
        self.assertEqual(z, x.tanh() + y.tanh())

        # Checking we can call a method defined not in the main C++ file.
        z = module.exp_add(x, y)
        self.assertEqual(z, x.exp() + y.exp())

        # Checking we can use this JIT-compiled class.
        doubler = module.Doubler(2, 2)
        self.assertIsNone(doubler.get().grad)
        self.assertEqual(doubler.get().sum(), 4)
        self.assertEqual(doubler.forward().sum(), 8)

    def test_jit_stale_lock_file_does_not_deadlock(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/189245:
        # a leftover 'lock' file (e.g. from a builder killed by SIGKILL/OOM)
        # must not deadlock later loads. Run in a subprocess so a regression
        # (an infinite wait) surfaces as a timeout instead of hanging the job.
        build_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, build_dir, ignore_errors=True)
        # Simulate the stale lock left behind by a forcefully killed builder.
        open(os.path.join(build_dir, "lock"), "w").close()
        script = "\n".join(
            [
                "import torch.utils.cpp_extension as ext",
                "m = ext.load_inline(",
                "    name='stale_lock_ext',",
                "    cpp_sources='int forty_two() { return 42; }',",
                "    functions=['forty_two'],",
                f"    build_directory={build_dir!r},",
                "    verbose=True)",
                "assert m.forty_two() == 42",
                "print('STALE_LOCK_OK')",
            ]
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            self.fail("cpp_extension.load() deadlocked on a stale lock file (#189245)")
        self.assertIn("STALE_LOCK_OK", proc.stdout, msg=proc.stderr)

    def test_inline_jit_compile_extension_with_functions_as_list(self):
        cpp_source = """
        torch::Tensor tanh_add(torch::Tensor x, torch::Tensor y) {
          return x.tanh() + y.tanh();
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension_with_functions_list",
            cpp_sources=cpp_source,
            functions="tanh_add",
            verbose=True,
        )

        self.assertEqual(module.tanh_add.__doc__.split("\n")[2], "tanh_add")

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        z = module.tanh_add(x, y)
        self.assertEqual(z, x.tanh() + y.tanh())

    def test_inline_jit_compile_extension_with_functions_as_dict(self):
        cpp_source = """
        torch::Tensor tanh_add(torch::Tensor x, torch::Tensor y) {
          return x.tanh() + y.tanh();
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension_with_functions_dict",
            cpp_sources=cpp_source,
            functions={"tanh_add": "Tanh and then sum :D"},
            verbose=True,
        )

        self.assertEqual(module.tanh_add.__doc__.split("\n")[2], "Tanh and then sum :D")

    def test_hip_jit_hipcc_flags(self):
        # load() also hands extra_cflags to hipcc for HIP extensions. On Windows they
        # may include MSVC-syntax flags, which hipcc's clang driver reads as input
        # file paths, so only those are dropped.
        ce = torch.utils.cpp_extension
        default_arch = "--offload-arch=gfx1201"
        user_arch = "--offload-arch=gfx942"

        def ninja_flags(is_windows, extra_cflags, extra_cuda_cflags=()):
            captured = {}
            with (
                mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx1201"}),
                mock.patch.object(ce, "IS_WINDOWS", is_windows),
                mock.patch.object(ce, "IS_HIP_EXTENSION", True),
                mock.patch.object(ce, "COMMON_HIP_FLAGS", list(ce.COMMON_HIP_FLAGS)),
                mock.patch.object(ce, "include_paths", return_value=[]),
                mock.patch.object(ce, "library_paths", return_value=[]),
                mock.patch.object(ce, "_prepare_ldflags", return_value=[]),
                mock.patch.object(
                    ce,
                    "_write_ninja_file",
                    side_effect=lambda **kw: captured.update(kw),
                ),
            ):
                ce._write_ninja_file_to_build_library(
                    path="build.ninja",
                    name="ext",
                    sources=["kernel.cu"],
                    extra_cflags=list(extra_cflags),
                    extra_cuda_cflags=list(extra_cuda_cflags),
                    extra_sycl_cflags=[],
                    extra_ldflags=[],
                    extra_include_paths=[],
                    with_cuda=True,
                    with_sycl=False,
                    is_standalone=False,
                )
            return captured["cflags"], captured["cuda_cflags"]

        portable = ["-DFOO=1", "-IC:/custom/headers", "-O3"]
        cflags, hip_flags = ninja_flags(
            True, ["/O2", "/std:c++17", *portable], ["-DBAR=1"]
        )
        for flag in ["/O2", "/std:c++17", *portable]:
            self.assertIn(flag, cflags)
        self.assertNotIn("/O2", hip_flags)
        self.assertNotIn("/std:c++17", hip_flags)
        for flag in [*portable, "-DBAR=1", default_arch]:
            self.assertIn(flag, hip_flags)

        # A user arch replaces the default one, from either flag list.
        for is_windows in (True, False):
            for extra_cflags, extra_cuda_cflags in (
                ([user_arch], []),
                ([], [user_arch]),
            ):
                _, hip_flags = ninja_flags(is_windows, extra_cflags, extra_cuda_cflags)
                self.assertIn(user_arch, hip_flags)
                self.assertNotIn(default_arch, hip_flags)

        # Linux passes extra_cflags through unchanged.
        _, hip_flags = ninja_flags(False, ["-O3", "-DFOO"])
        self.assertIn("-O3", hip_flags)
        self.assertIn("-DFOO", hip_flags)

    def test_inline_jit_generated_bindings_gil_not_used(self):
        variants = (
            ("default", {}, False),
            ("enabled", {"gil_not_used": True}, True),
            ("disabled", {"gil_not_used": False}, False),
        )

        for name, options, expects_gil_not_used in variants:
            with (
                self.subTest(name=name),
                tempfile.TemporaryDirectory() as build_directory,
            ):
                with (
                    mock.patch.object(
                        torch.utils.cpp_extension,
                        "remove_extension_h_precompiler_headers",
                    ),
                    mock.patch.object(
                        torch.utils.cpp_extension,
                        "_jit_compile",
                    ),
                ):
                    torch.utils.cpp_extension.load_inline(
                        name=f"inline_jit_extension_gil_not_used_{name}",
                        cpp_sources="int add_one(int value) { return value + 1; }",
                        functions="add_one",
                        build_directory=build_directory,
                        **options,
                    )

                with open(os.path.join(build_directory, "main.cpp")) as source_file:
                    generated_source = source_file.read()

                gil_not_used_declaration = (
                    "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, "
                    "pybind11::mod_gil_not_used()) {"
                )
                gil_used_declaration = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
                expected_declaration, unexpected_declaration = (
                    (gil_not_used_declaration, gil_used_declaration)
                    if expects_gil_not_used
                    else (gil_used_declaration, gil_not_used_declaration)
                )
                self.assertIn(expected_declaration, generated_source)
                self.assertNotIn(unexpected_declaration, generated_source)

    # cuDNN prefix discovery: pure path-logic tests, nothing is compiled.

    @unittest.skipIf(
        IS_WINDOWS or torch.version.hip is not None,
        "cuDNN prefix discovery is Linux/CUDA-only",
    )
    def test_cudnn_conda_prefix_discovery(self):
        cpp = torch.utils.cpp_extension
        with tempfile.TemporaryDirectory() as root:
            conda_prefix = os.path.join(root, "conda_env")
            cuda_home = os.path.join(root, "cuda")
            os.makedirs(os.path.join(conda_prefix, "include"))
            os.makedirs(os.path.join(conda_prefix, "lib"))
            open(os.path.join(conda_prefix, "include", "cudnn.h"), "w").close()
            os.makedirs(os.path.join(cuda_home, "include"))
            # $CONDA_PREFIX is probed when cudnn.h is not reachable via CUDA_HOME
            with (
                mock.patch.dict(os.environ, {"CONDA_PREFIX": conda_prefix}),
                mock.patch.object(cpp, "CUDA_HOME", cuda_home),
            ):
                self.assertEqual(cpp._find_cudnn_home(), conda_prefix)
            # the discovered prefix feeds include/library paths, with conda-style 'lib'
            with (
                mock.patch.object(cpp, "CUDA_HOME", cuda_home),
                mock.patch.object(cpp, "CUDNN_HOME", conda_prefix),
            ):
                self.assertIn(
                    os.path.join(conda_prefix, "include"),
                    cpp.include_paths(device_type="cuda"),
                )
                self.assertIn(
                    os.path.join(conda_prefix, "lib"),
                    cpp.library_paths(device_type="cuda"),
                )

    @unittest.skipIf(
        IS_WINDOWS or torch.version.hip is not None,
        "cuDNN prefix discovery is Linux/CUDA-only",
    )
    def test_cudnn_pip_wheel_discovery(self):
        cpp = torch.utils.cpp_extension
        with tempfile.TemporaryDirectory() as root:
            site_packages = os.path.join(root, "site-packages")
            cudnn_prefix = os.path.join(site_packages, "nvidia", "cudnn")
            cuda_home = os.path.join(root, "cuda")
            os.makedirs(os.path.join(cudnn_prefix, "include"))
            os.makedirs(os.path.join(cudnn_prefix, "lib"))
            open(os.path.join(cudnn_prefix, "include", "cudnn.h"), "w").close()
            os.makedirs(os.path.join(cuda_home, "include"))
            # the wheel candidate is resolved from sysconfig purelib, not torch.__file__
            with (
                mock.patch.dict(os.environ, {"CONDA_PREFIX": ""}),
                mock.patch.object(cpp.sys, "prefix", cuda_home),
                mock.patch.object(
                    cpp.sysconfig, "get_paths", return_value={"purelib": site_packages}
                ),
                mock.patch.object(cpp, "CUDA_HOME", cuda_home),
            ):
                self.assertEqual(cpp._find_cudnn_home(), cudnn_prefix)

    @unittest.skipIf(
        IS_WINDOWS or torch.version.hip is not None,
        "cuDNN prefix discovery is Linux/CUDA-only",
    )
    def test_cudnn_toolkit_coinstall_is_unchanged(self):
        cpp = torch.utils.cpp_extension
        with tempfile.TemporaryDirectory() as root:
            cuda_home = os.path.join(root, "cuda")
            os.makedirs(os.path.join(cuda_home, "include"))
            open(os.path.join(cuda_home, "include", "cudnn.h"), "w").close()
            # cudnn.h already reachable via CUDA_HOME -> no discovery
            with (
                mock.patch.dict(os.environ, {"CONDA_PREFIX": root}),
                mock.patch.object(cpp, "CUDA_HOME", cuda_home),
            ):
                self.assertIsNone(cpp._find_cudnn_home())

    @unittest.skipIf(
        IS_WINDOWS or torch.version.hip is not None,
        "cuDNN prefix discovery is Linux/CUDA-only",
    )
    def test_cudnn_lib_dir_prefers_lib64_else_lib(self):
        cpp = torch.utils.cpp_extension
        with tempfile.TemporaryDirectory() as root:
            cuda_home = os.path.join(root, "cuda")
            os.makedirs(os.path.join(cuda_home, "lib64"))
            for lib_dir in ("lib64", "lib"):
                with self.subTest(lib_dir=lib_dir):
                    cudnn_prefix = os.path.join(root, f"cudnn_{lib_dir}")
                    os.makedirs(os.path.join(cudnn_prefix, lib_dir))
                    with (
                        mock.patch.object(cpp, "CUDA_HOME", cuda_home),
                        mock.patch.object(cpp, "CUDNN_HOME", cudnn_prefix),
                    ):
                        self.assertIn(
                            os.path.join(cudnn_prefix, lib_dir),
                            cpp.library_paths(device_type="cuda"),
                        )

    @unittest.skipIf(
        IS_WINDOWS or torch.version.hip is not None,
        "cuDNN prefix discovery is Linux/CUDA-only",
    )
    def test_cudnn_unactivated_conda_env_discovery(self):
        # $CONDA_PREFIX is only set on activation; probe sys.prefix instead
        cpp = torch.utils.cpp_extension
        with tempfile.TemporaryDirectory() as root:
            conda_prefix = os.path.join(root, "conda_env")
            cuda_home = os.path.join(root, "cuda")
            os.makedirs(os.path.join(conda_prefix, "include"))
            os.makedirs(os.path.join(conda_prefix, "conda-meta"))
            open(os.path.join(conda_prefix, "include", "cudnn.h"), "w").close()
            os.makedirs(os.path.join(cuda_home, "include"))
            with (
                mock.patch.dict(os.environ, {"CONDA_PREFIX": ""}),
                mock.patch.object(cpp.sys, "prefix", conda_prefix),
                mock.patch.object(cpp, "CUDA_HOME", cuda_home),
            ):
                self.assertEqual(cpp._find_cudnn_home(), conda_prefix)

    def test_cudnn_env_var_takes_precedence_over_discovery(self):
        # not skipped on Windows/ROCm: env-var precedence is platform-independent.
        # CUDNN_HOME is resolved once at import, so check in a subprocess.
        with tempfile.TemporaryDirectory() as root:
            explicit = os.path.join(root, "explicit_cudnn")
            os.makedirs(explicit)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import torch.utils.cpp_extension as ce; print(ce.CUDNN_HOME)",
                ],
                capture_output=True,
                text=True,
                timeout=300,
                env={**os.environ, "CUDNN_HOME": explicit},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(proc.stdout.strip(), explicit)

    @unittest.skipUnless(
        sysconfig.get_config_var("Py_GIL_DISABLED") == 1,
        "requires free-threaded Python",
    )
    def test_inline_jit_generated_bindings_keep_gil_disabled(self):
        script = """
import sys
import tempfile

import torch.utils.cpp_extension

assert not sys._is_gil_enabled()
with tempfile.TemporaryDirectory() as build_directory:
    module = torch.utils.cpp_extension.load_inline(
        name="inline_jit_extension_gil_not_used_runtime",
        cpp_sources="int add_one(int value) { return value + 1; }",
        functions="add_one",
        build_directory=build_directory,
        gil_not_used=True,
        verbose=True,
    )
    assert module.add_one(1) == 2
    assert not sys._is_gil_enabled()
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_inline_jit_compile_extension_multiple_sources_and_no_functions(self):
        cpp_source1 = """
        torch::Tensor sin_add(torch::Tensor x, torch::Tensor y) {
          return x.sin() + y.sin();
        }
        """

        cpp_source2 = """
        #include <torch/extension.h>
        torch::Tensor sin_add(torch::Tensor x, torch::Tensor y);
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
          m.def("sin_add", &sin_add, "sin(x) + sin(y)");
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension",
            cpp_sources=[cpp_source1, cpp_source2],
            verbose=True,
        )

        x = torch.randn(4, 4)
        y = torch.randn(4, 4)

        z = module.sin_add(x, y)
        self.assertEqual(z, x.sin() + y.sin())

    def test_inline_jit_compile_extension_throws_when_functions_is_bad(self):
        with self.assertRaises(ValueError):
            torch.utils.cpp_extension.load_inline(
                name="invalid_jit_extension", cpp_sources="", functions=5
            )

    def test_lenient_flag_handling_in_jit_extensions(self):
        cpp_source = """
        torch::Tensor tanh_add(torch::Tensor x, torch::Tensor y) {
          return x.tanh() + y.tanh();
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="lenient_flag_handling_extension",
            cpp_sources=cpp_source,
            functions="tanh_add",
            extra_cflags=["-g\n\n", "-O0 -Wall"],
            extra_include_paths=["       cpp_extensions\n"],
            verbose=True,
        )

        x = torch.zeros(100, dtype=torch.float32)
        y = torch.zeros(100, dtype=torch.float32)
        z = module.tanh_add(x, y).cpu()
        self.assertEqual(z, x.tanh() + y.tanh())

    def test_reload_jit_extension(self):
        def compile(code):
            return torch.utils.cpp_extension.load_inline(
                name="reloaded_jit_extension",
                cpp_sources=code,
                functions="f",
                verbose=True,
            )

        module = compile("int f() { return 123; }")
        self.assertEqual(module.f(), 123)

        module = compile("int f() { return 456; }")
        self.assertEqual(module.f(), 456)
        module = compile("int f() { return 456; }")
        self.assertEqual(module.f(), 456)

        module = compile("int f() { return 789; }")
        self.assertEqual(module.f(), 789)

    @unittest.skipIf(
        "utf" not in locale.getlocale()[1].lower(), "Only test in UTF-8 locale"
    )
    def test_load_with_non_platform_default_encoding(self):
        # Assume the code is saved in UTF-8, but the locale is set to a different encoding.
        # You might encounter decoding errors in ExtensionVersioner.
        # But this case is quite hard to cover because CI environments may not in non-latin locale.
        # So the following code just test source file in gbk and locale in utf-8.

        cpp_source = """
        #include <torch/extension.h>

        // Non-latin1 character test: 字符.
        // It will cause utf-8 decoding error.

        int f() { return 123; }
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
            m.def("f", &f, "f");
        }
        """

        build_dir = tempfile.mkdtemp()
        src_path = os.path.join(build_dir, "main.cpp")

        with open(src_path, encoding="gbk", mode="w") as f:
            f.write(cpp_source)

        module = torch.utils.cpp_extension.load(
            name="non_default_encoding",
            sources=src_path,
            verbose=True,
        )
        self.assertEqual(module.f(), 123)

    def test_cpp_frontend_module_has_same_output_as_python(self, dtype=torch.double):
        extension = torch.utils.cpp_extension.load(
            name="cpp_frontend_extension",
            sources="cpp_extensions/cpp_frontend_extension.cpp",
            verbose=True,
        )

        input = torch.randn(2, 5, dtype=dtype)
        cpp_linear = extension.Net(5, 2)
        cpp_linear.to(dtype)
        python_linear = torch.nn.Linear(5, 2).to(dtype)

        # First make sure they have the same parameters
        cpp_parameters = dict(cpp_linear.named_parameters())
        with torch.no_grad():
            python_linear.weight.copy_(cpp_parameters["fc.weight"])
            python_linear.bias.copy_(cpp_parameters["fc.bias"])

        cpp_output = cpp_linear.forward(input)
        python_output = python_linear(input)
        self.assertEqual(cpp_output, python_output)

        cpp_output.sum().backward()
        python_output.sum().backward()

        for p in cpp_linear.parameters():
            self.assertFalse(p.grad is None)

        self.assertEqual(cpp_parameters["fc.weight"].grad, python_linear.weight.grad)
        self.assertEqual(cpp_parameters["fc.bias"].grad, python_linear.bias.grad)

    def test_cpp_frontend_module_python_inter_op(self):
        extension = torch.utils.cpp_extension.load(
            name="cpp_frontend_extension",
            sources="cpp_extensions/cpp_frontend_extension.cpp",
            verbose=True,
        )

        # Create a torch.nn.Module which uses the C++ module as a submodule.
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.x = torch.nn.Parameter(torch.tensor(1.0))
                self.net = extension.Net(3, 5)

            def forward(self, input):
                return self.net.forward(input) + self.x

        net = extension.Net(5, 2)
        net.double()
        net.to(torch.get_default_dtype())
        self.assertEqual(str(net), "Net")

        # Further embed the torch.nn.Module into a Sequential, and also add the
        # C++ module as an element of the Sequential.
        sequential = torch.nn.Sequential(M(), torch.nn.Tanh(), net, torch.nn.Sigmoid())

        input = torch.randn(2, 3)
        # Try calling the module!
        output = sequential.forward(input)
        # The call operator is bound to forward too.
        self.assertEqual(output, sequential(input))
        self.assertEqual(list(output.shape), [2, 2])

        # Do changes on the module hierarchy.
        old_dtype = torch.get_default_dtype()
        sequential.to(torch.float64)
        sequential.to(torch.float32)
        sequential.to(old_dtype)
        self.assertEqual(sequential[2].parameters()[0].dtype, old_dtype)

        # Make sure we can access these methods recursively.
        self.assertEqual(
            len(list(sequential.parameters())), len(net.parameters()) * 2 + 1
        )
        self.assertEqual(
            len(list(sequential.named_parameters())),
            len(net.named_parameters()) * 2 + 1,
        )
        self.assertEqual(len(list(sequential.buffers())), len(net.buffers()) * 2)
        self.assertEqual(len(list(sequential.modules())), 8)

        # Test clone()
        net2 = net.clone()
        self.assertEqual(len(net.parameters()), len(net2.parameters()))
        self.assertEqual(len(net.buffers()), len(net2.buffers()))
        self.assertEqual(len(net.modules()), len(net2.modules()))

        # Try differentiating through the whole module.
        for parameter in net.parameters():
            self.assertIsNone(parameter.grad)
        output.sum().backward()
        for parameter in net.parameters():
            self.assertFalse(parameter.grad is None)
            self.assertGreater(parameter.grad.sum(), 0)

        # Try calling zero_grad()
        net.zero_grad()
        for p in net.parameters():
            if p.grad is not None:
                raise AssertionError("zero_grad defaults to setting grads to None")

        # Test train(), eval(), training (a property)
        self.assertTrue(net.training)
        net.eval()
        self.assertFalse(net.training)
        net.train()
        self.assertTrue(net.training)
        net.eval()

        # Try calling the additional methods we registered.
        biased_input = torch.randn(4, 5)
        output_before = net.forward(biased_input)
        bias = net.get_bias().clone()
        self.assertEqual(list(bias.shape), [2])
        net.set_bias(bias + 1)
        self.assertEqual(net.get_bias(), bias + 1)
        output_after = net.forward(biased_input)

        self.assertNotEqual(output_before, output_after)

        # Try accessing parameters
        self.assertEqual(len(net.parameters()), 2)
        np = net.named_parameters()
        self.assertEqual(len(np), 2)
        self.assertIn("fc.weight", np)
        self.assertIn("fc.bias", np)

        self.assertEqual(len(net.buffers()), 1)
        nb = net.named_buffers()
        self.assertEqual(len(nb), 1)
        self.assertIn("buf", nb)
        self.assertEqual(nb[0][1], torch.eye(5))

    def test_cpp_frontend_module_has_up_to_date_attributes(self):
        extension = torch.utils.cpp_extension.load(
            name="cpp_frontend_extension",
            sources="cpp_extensions/cpp_frontend_extension.cpp",
            verbose=True,
        )

        net = extension.Net(5, 2)

        self.assertEqual(len(net._parameters), 0)
        net.add_new_parameter("foo", torch.eye(5))
        self.assertEqual(len(net._parameters), 1)

        self.assertEqual(len(net._buffers), 1)
        net.add_new_buffer("bar", torch.eye(5))
        self.assertEqual(len(net._buffers), 2)

        self.assertEqual(len(net._modules), 1)
        net.add_new_submodule("fc2")
        self.assertEqual(len(net._modules), 2)

    def test_returns_shared_library_path_when_is_python_module_is_true(self):
        source = """
        #include <torch/script.h>
        torch::Tensor func(torch::Tensor x) { return x; }
        static torch::RegisterOperators r("test::func", &func);
        """
        torch.utils.cpp_extension.load_inline(
            name="is_python_module",
            cpp_sources=source,
            functions="func",
            verbose=True,
            is_python_module=False,
        )
        self.assertEqual(torch.ops.test.func(torch.eye(5)), torch.eye(5))

    def test_set_default_type_also_changes_aten_default_type(self):
        module = torch.utils.cpp_extension.load_inline(
            name="test_set_default_type",
            cpp_sources="torch::Tensor get() { return torch::empty({}); }",
            functions="get",
            verbose=True,
        )

        initial_default = torch.get_default_dtype()
        try:
            self.assertEqual(module.get().dtype, initial_default)
            torch.set_default_dtype(torch.float64)
            self.assertEqual(module.get().dtype, torch.float64)
            torch.set_default_dtype(torch.float32)
            self.assertEqual(module.get().dtype, torch.float32)
            torch.set_default_dtype(torch.float16)
            self.assertEqual(module.get().dtype, torch.float16)
        finally:
            torch.set_default_dtype(initial_default)

    def test_compilation_error_formatting(self):
        # Test that the missing-semicolon error message has linebreaks in it.
        # This'll fail if the message has been munged into a single line.
        # It's hard to write anything more specific as every compiler has it's own
        # error formatting.
        with self.assertRaises(RuntimeError) as e:
            torch.utils.cpp_extension.load_inline(
                name="test_compilation_error_formatting",
                cpp_sources="int main() { return 0 }",
            )
        pattern = r".*(\\n|\\r).*"
        self.assertNotRegex(str(e), pattern)

    def test_cpp17_build_fails_with_clear_error(self):
        # cpp_extension's own -std flag comes first, so a user flag wins.
        std_flag = "/std:c++17" if IS_WINDOWS else "-std=c++17"
        msg = r"C\+\+20 or later compatible compiler is required"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.utils.cpp_extension.load_inline(
                name="test_cpp17_build_fails_with_clear_error",
                cpp_sources="int f() { return 0; }",
                extra_cflags=[std_flag],
            )

    def test_warning(self):
        # Note: the module created from this source will include the py::key_error
        # symbol. But because of visibility and the fact that it lives in a
        # different compilation unit than pybind, this trips up ubsan even though
        # it is fine. "ubsan.supp" thus needs to contain "vptr:warn_mod.so".
        source = """
        // error_type:
        // 0: no error
        // 1: torch::TypeError
        // 2: python_error()
        // 3: py::error_already_set
        at::Tensor foo(at::Tensor x, int error_type) {
            std::ostringstream err_stream;
            err_stream << "Error with "  << x.type();

            TORCH_WARN(err_stream.str());
            if(error_type == 1) {
                throw torch::TypeError(err_stream.str().c_str());
            }
            if(error_type == 2) {
                PyObject* obj = PyTuple_New(-1);
                TORCH_CHECK(!obj);
                // Pretend it was caught in a different thread and restored here
                auto e = python_error();
                e.persist();
                e.restore();
                throw e;
            }
            if(error_type == 3) {
                throw py::key_error(err_stream.str());
            }
            return x.cos();
        }
        """

        # Ensure double type for hard-coded c name below
        t = torch.rand(2).double()
        cpp_tensor_name = r"CPUDoubleType"

        # Without error handling, the warnings cannot be caught
        warn_mod = torch.utils.cpp_extension.load_inline(
            name="warn_mod",
            cpp_sources=[source],
            functions=["foo"],
            with_pytorch_error_handling=False,
        )

        with warnings.catch_warnings(record=True) as w:
            warn_mod.foo(t, 0)
            self.assertEqual(len(w), 0)

            with self.assertRaisesRegex(TypeError, t.type()):
                warn_mod.foo(t, 1)
            self.assertEqual(len(w), 0)

            with self.assertRaisesRegex(
                SystemError, "bad argument to internal function"
            ):
                warn_mod.foo(t, 2)
            self.assertEqual(len(w), 0)

            with self.assertRaisesRegex(KeyError, cpp_tensor_name):
                warn_mod.foo(t, 3)
            self.assertEqual(len(w), 0)

        warn_mod = torch.utils.cpp_extension.load_inline(
            name="warn_mod",
            cpp_sources=[source],
            functions=["foo"],
            with_pytorch_error_handling=True,
        )

        with warnings.catch_warnings(record=True) as w:
            # Caught with no error should be detected
            warn_mod.foo(t, 0)
            self.assertEqual(len(w), 1)

            # Caught with cpp error should also be detected
            with self.assertRaisesRegex(TypeError, t.type()):
                warn_mod.foo(t, 1)
            self.assertEqual(len(w), 2)

            # Caught with python error should also be detected
            with self.assertRaisesRegex(
                SystemError, "bad argument to internal function"
            ):
                warn_mod.foo(t, 2)
            self.assertEqual(len(w), 3)

            # Caught with pybind error should also be detected
            # Note that there is no type name translation for pybind errors
            with self.assertRaisesRegex(KeyError, cpp_tensor_name):
                warn_mod.foo(t, 3)
            self.assertEqual(len(w), 4)

        # Make sure raising warnings are handled properly
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("error")

            # No error, the warning should raise
            with self.assertRaisesRegex(UserWarning, t.type()):
                warn_mod.foo(t, 0)
            self.assertEqual(len(w), 0)

            # Another error happened, the warning is ignored
            with self.assertRaisesRegex(TypeError, t.type()):
                warn_mod.foo(t, 1)
            self.assertEqual(len(w), 0)

    def test_autograd_from_cpp(self):
        source = """
        void run_back(at::Tensor x) {
            x.backward({});
        }

        void run_back_no_gil(at::Tensor x) {
            pybind11::gil_scoped_release no_gil;
            x.backward({});
        }
        """

        class MyFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, gx):
                return gx

        test_backward_deadlock = torch.utils.cpp_extension.load_inline(
            name="test_backward_deadlock",
            cpp_sources=[source],
            functions=["run_back", "run_back_no_gil"],
        )

        # This used to deadlock
        inp = torch.rand(20, requires_grad=True)
        loss = MyFn.apply(inp).sum()
        with self.assertRaisesRegex(
            RuntimeError, "The autograd engine was called while holding the GIL."
        ):
            test_backward_deadlock.run_back(loss)

        inp = torch.rand(20, requires_grad=True)
        loss = MyFn.apply(inp).sum()
        test_backward_deadlock.run_back_no_gil(loss)

    def test_custom_compound_op_autograd(self):
        # Test that a custom compound op (i.e. a custom op that just calls other aten ops)
        # correctly returns gradients of those other ops

        source = """
        #include <torch/library.h>
        torch::Tensor my_add(torch::Tensor x, torch::Tensor y) {
          return x + y;
        }
        TORCH_LIBRARY(my, m) {
            m.def("add", &my_add);
        }
        """

        torch.utils.cpp_extension.load_inline(
            name="is_python_module",
            cpp_sources=source,
            verbose=True,
            is_python_module=False,
        )

        a = torch.randn(5, 5, requires_grad=True)
        b = torch.randn(5, 5, requires_grad=True)

        for fast_mode in (True, False):
            gradcheck(torch.ops.my.add, [a, b], eps=1e-2, fast_mode=fast_mode)

    def test_custom_functorch_error(self):
        # Test that a custom C++ Function raises an error under functorch transforms
        identity_m = torch.utils.cpp_extension.load(
            name="identity",
            sources=["cpp_extensions/identity.cpp"],
        )

        t = torch.randn(3, requires_grad=True)

        msg = r"cannot use C\+\+ torch::autograd::Function with functorch"
        with self.assertRaisesRegex(RuntimeError, msg):
            torch.func.vmap(identity_m.identity)(t)

        with self.assertRaisesRegex(RuntimeError, msg):
            torch.func.grad(identity_m.identity)(t)

    def test_gen_extension_h_pch(self):
        if not IS_LINUX:
            return

        source = """
        at::Tensor sin_add(at::Tensor x, at::Tensor y) {
            return x.sin() + y.sin();
        }
        """

        head_file_pch = os.path.join(_TORCH_PATH, "include", "torch", "extension.h.gch")
        head_file_signature = os.path.join(
            _TORCH_PATH, "include", "torch", "extension.h.sign"
        )

        remove_extension_h_precompiler_headers()
        pch_exist = os.path.exists(head_file_pch)
        signature_exist = os.path.exists(head_file_signature)
        self.assertEqual(pch_exist, False)
        self.assertEqual(signature_exist, False)

        torch.utils.cpp_extension.load_inline(
            name="inline_extension_with_pch",
            cpp_sources=[source],
            functions=["sin_add"],
            verbose=True,
            use_pch=True,
        )
        pch_exist = os.path.exists(head_file_pch)
        signature_exist = os.path.exists(head_file_signature)

        compiler = get_cxx_compiler()
        if check_compiler_is_gcc(compiler):
            self.assertEqual(pch_exist, True)
            self.assertEqual(signature_exist, True)

    def test_aoti_torch_call_dispatcher(self):
        source = """
        #include <torch/csrc/inductor/aoti_runtime/utils.h>
        #include <torch/csrc/inductor/aoti_torch/utils.h>
        #include <torch/csrc/inductor/aoti_torch/c/shim.h>
        #include <torch/csrc/stable/stableivalue_conversions.h>

        using RAIIATH = torch::aot_inductor::RAIIAtenTensorHandle;

        at::Tensor my_abs(at::Tensor x) {
        StableIValue stack[1];
        RAIIATH raii(torch::aot_inductor::new_tensor_handle(std::move(x)));
        stack[0] = torch::stable::detail::from(raii.release());
        aoti_torch_call_dispatcher("aten::abs", "", stack);
        RAIIATH res(torch::stable::detail::to<AtenTensorHandle>(stack[0]));
        return *reinterpret_cast<at::Tensor*>(res.release());
        }

        at::Tensor my_floor(at::Tensor x) {
        StableIValue stack[1];
        RAIIATH raii(torch::aot_inductor::new_tensor_handle(std::move(x)));
        stack[0] = torch::stable::detail::from(raii.release());
        aoti_torch_call_dispatcher("aten::floor", "", stack);
        RAIIATH res(torch::stable::detail::to<AtenTensorHandle>(stack[0]));
        return *reinterpret_cast<at::Tensor*>(res.release());
        }
        """
        module = torch.utils.cpp_extension.load_inline(
            name="inline_extension_using_shim_dispatcher",
            cpp_sources=[source],
            functions=["my_abs", "my_floor"],
        )

        t = torch.rand(2, 3) - 1.0
        floor_t = module.my_floor(t)
        abs_t = module.my_abs(t)
        self.assertEqual(abs_t, torch.abs(t))
        self.assertEqual(floor_t, torch.floor(t))

    def test_from_blob_stable_api(self):
        source = """
        #include <torch/csrc/stable/ops.h>
        #include <torch/extension.h>
        #include <vector>

        // Test using the stable API torch::stable::from_blob
        at::Tensor test_stable_from_blob() {
            // Allocate data buffer with known values
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            // Create tensor using stable API
            torch::stable::Tensor stable_tensor = torch::stable::from_blob(
                data.data(),
                {2, 3},
                {3, 1},
                torch::stable::Device(torch::headeronly::DeviceType::CPU, 0),
                torch::headeronly::ScalarType::Float
            );

            // Convert stable::Tensor to at::Tensor for return
            // The stable::Tensor wraps an AtenTensorHandle, we need to extract the underlying tensor
            AtenTensorHandle handle = stable_tensor.get();
            return *reinterpret_cast<at::Tensor*>(handle);
        }

        // Test using the standard torch::from_blob as reference
        at::Tensor test_reference_from_blob() {
            // Use the same data buffer
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            // Create tensor using standard API
            auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
            at::Tensor ref_tensor = torch::from_blob(
                data.data(),
                {2, 3},
                {3, 1},
                options
            );

            return ref_tensor;
        }

        // Test with non-contiguous strides
        at::Tensor test_stable_from_blob_strided() {
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            // Create a non-contiguous view: shape [2, 2] with stride [3, 1]
            // This will select elements at indices [0,1] and [3,4]
            torch::stable::Tensor stable_tensor = torch::stable::from_blob(
                data.data(),
                {2, 2},
                {3, 1},
                torch::stable::Device(torch::headeronly::DeviceType::CPU, 0),
                torch::headeronly::ScalarType::Float
            );

            AtenTensorHandle handle = stable_tensor.get();
            return *reinterpret_cast<at::Tensor*>(handle);
        }

        at::Tensor test_reference_from_blob_strided() {
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
            at::Tensor ref_tensor = torch::from_blob(
                data.data(),
                {2, 2},
                {3, 1},
                options
            );

            return ref_tensor;
        }

        // Test with storage offset
        at::Tensor test_stable_from_blob_offset() {
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            // Create tensor starting from offset 2 (third element)
            torch::stable::Tensor stable_tensor = torch::stable::from_blob(
                data.data(),
                {2, 2},
                {2, 1},
                torch::stable::Device(torch::headeronly::DeviceType::CPU, 0),
                torch::headeronly::ScalarType::Float,
                2  // storage_offset - start from data[2]
            );

            AtenTensorHandle handle = stable_tensor.get();
            return *reinterpret_cast<at::Tensor*>(handle);
        }

        at::Tensor test_reference_from_blob_offset() {
            static std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

            auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
            // Note: torch::from_blob doesn't support storage_offset directly,
            // so we create from blob and then apply offset
            at::Tensor ref_tensor = torch::from_blob(
                data.data() + 2,  // pointer offset instead
                {2, 2},
                {2, 1},
                options
            );

            return ref_tensor;
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="test_from_blob_stable",
            cpp_sources=[source],
            functions=[
                "test_stable_from_blob",
                "test_reference_from_blob",
                "test_stable_from_blob_strided",
                "test_reference_from_blob_strided",
                "test_stable_from_blob_offset",
                "test_reference_from_blob_offset",
            ],
        )

        # Test basic from_blob
        stable_result = module.test_stable_from_blob()
        reference_result = module.test_reference_from_blob()
        self.assertEqual(stable_result, reference_result)

        # Test with non-contiguous strides
        stable_strided = module.test_stable_from_blob_strided()
        reference_strided = module.test_reference_from_blob_strided()
        self.assertEqual(stable_strided, reference_strided)

        # Test with storage offset
        stable_offset = module.test_stable_from_blob_offset()
        reference_offset = module.test_reference_from_blob_offset()
        self.assertEqual(stable_offset, reference_offset)

    @unittest.skipIf(
        not IS_LINUX or not check_compiler_is_gcc(get_cxx_compiler()),
        "PCH is only available on Linux with GCC",
    )
    def test_pch_command_injection(self):
        """Tests that PCH compilation is not vulnerable to command injection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exploit_file = os.path.join(tmpdir, "pch_exploit")
            # If executed by shell, this would create exploit_file
            payload = f'; echo vulnerable > "{exploit_file}"'
            cpp_source = "void foo() {}"

            # Try to compile with malicious payload in extra_cflags
            # The compilation may succeed or fail, but the key test is whether
            # the shell command in the payload gets executed
            try:
                torch.utils.cpp_extension.load_inline(
                    name="test_pch_injection",
                    cpp_sources=cpp_source,
                    functions=["foo"],
                    extra_cflags=[payload],
                    use_pch=True,
                    verbose=True,
                )
            except RuntimeError:
                # Compilation failure is expected since payload is not a valid flag
                pass

            # The critical security check: verify the shell command was NOT executed
            self.assertFalse(
                os.path.exists(exploit_file),
                "Command injection vulnerability detected!",
            )

    def test_torch_check_eq_stacktrace(self):
        """Test that TORCH_CHECK_EQ includes C++ stack trace when TORCH_SHOW_CPP_STACKTRACES=1.

        When TORCH_SHOW_CPP_STACKTRACES=1, errors from TORCH_CHECK_EQ should include
        a C++ stack trace via DealWithFatal's call to GetFetchStackTrace.
        Since this env var is cached on first use, we use subprocess to test both cases.
        """
        test_script = """
import torch
import torch.utils.cpp_extension

cpp_source = '''
#include <c10/util/Exception.h>

void trigger_torch_check_eq_failure() {
    int a = 1;
    int b = 2;
    TORCH_CHECK_EQ(a, b) << "This check should fail";
}
'''

module = torch.utils.cpp_extension.load_inline(
    name="test_torch_check_eq_stacktrace",
    cpp_sources=cpp_source,
    functions=["trigger_torch_check_eq_failure"],
    verbose=False,
)

try:
    module.trigger_torch_check_eq_failure()
except RuntimeError as e:
    print(str(e))
"""

        for show_cpp_stacktraces in [False, True]:
            with self.subTest(show_cpp_stacktraces=show_cpp_stacktraces):
                env = os.environ.copy()
                env["TORCH_SHOW_CPP_STACKTRACES"] = "1" if show_cpp_stacktraces else "0"
                env["PYTHONPATH"] = os.pathsep.join(sys.path)

                result = subprocess.run(
                    [sys.executable, "-c", test_script],
                    capture_output=True,
                    text=True,
                    env=env,
                )

                error_message = result.stdout + result.stderr

                self.assertIn(
                    "Check failed: a == b",
                    error_message,
                    f"Expected 'Check failed: a == b' in error message, got: {error_message}",
                )

                if show_cpp_stacktraces:
                    # C++ CapturedTraceback is not available on aarch64 due to:
                    # #if !defined(FBCODE_CAFFE2) && !defined(__aarch64__)
                    # in torch/csrc/Module.cpp
                    import platform

                    is_aarch64 = platform.machine() in ("aarch64", "arm64")
                    if not is_aarch64:
                        self.assertIn(
                            "C++ CapturedTraceback:",
                            error_message,
                            f"Expected C++ stack trace info in error message when TORCH_SHOW_CPP_STACKTRACES=1, got: {error_message}",
                        )
                    self.assertRegex(
                        error_message,
                        r"Exception raised from trigger_torch_check_eq_failure at .*[/\\]main.cpp:8",
                    )
                else:
                    self.assertNotIn(
                        "C++ CapturedTraceback:",
                        error_message,
                        f"Did not expect 'C++ CapturedTraceback:' in error message when TORCH_SHOW_CPP_STACKTRACES=0, got: {error_message}",
                    )

    def _write_ninja_sources(self, root, name, count=2):
        directory = os.path.join(root, name)
        os.makedirs(directory)
        sources = []
        for i in range(count):
            path = os.path.join(directory, f"{name}_{i}.cpp")
            with open(path, "w") as source:
                source.write(
                    "#ifndef MODE\n"
                    "#define MODE 0\n"
                    "#endif\n"
                    f"int {name}_{i}() {{ return MODE; }}\n"
                )
            sources.append(path)
        return sources

    def _compile_objects_into(self, sources, objects, build_directory, cflags):
        torch.utils.cpp_extension._write_ninja_file_and_compile_objects(
            sources=sources,
            objects=objects,
            cflags=cflags,
            post_cflags=[],
            cuda_cflags=None,
            cuda_post_cflags=None,
            cuda_dlink_post_cflags=None,
            sycl_cflags=None,
            sycl_post_cflags=None,
            sycl_dlink_post_cflags=None,
            build_directory=build_directory,
            verbose=False,
            with_cuda=False,
            with_sycl=False,
        )

    @unittest.skipIf(
        not torch.utils.cpp_extension.is_ninja_available(), "ninja is not available"
    )
    def test_parallel_build_ext_compiles_every_extension(self):
        # setuptools gives every extension of a project the same build_temp and
        # `build_ext -j` compiles them in threads, so two of them used to write
        # build.ninja and run ninja in that one directory at the same time. The
        # second build file replaced the first, and all but one extension came
        # out with no objects at all while still reporting success.
        obj_suffix = ".obj" if IS_WINDOWS else ".o"
        with tempfile.TemporaryDirectory() as root:
            shared = os.path.abspath(os.path.join(root, "temp.shared"))
            os.makedirs(shared)

            plan = {}
            for name in ("ext0", "ext1"):
                sources = self._write_ninja_sources(root, name)
                os.makedirs(os.path.join(shared, name))
                plan[name] = (
                    sources,
                    [
                        os.path.join(
                            shared,
                            name,
                            os.path.basename(s)[: -len(".cpp")] + obj_suffix,
                        )
                        for s in sources
                    ],
                )

            errors = []

            def build(name):
                sources, objects = plan[name]
                try:
                    self._compile_objects_into(sources, objects, shared, BASE_CFLAGS)
                except Exception as error:
                    errors.append(error)

            # every _run_ninja_build already fans out to #cpus+2 on its own
            with mock.patch.dict(os.environ, {"MAX_JOBS": "2"}):
                threads = [threading.Thread(target=build, args=(n,)) for n in plan]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

            if errors:
                raise errors[0]
            for name, (_, objects) in plan.items():
                for obj in objects:
                    self.assertTrue(
                        os.path.exists(obj),
                        f"compiling {name} reported success but produced no {obj}",
                    )

    @unittest.skipIf(
        not torch.utils.cpp_extension.is_ninja_available(), "ninja is not available"
    )
    @common.parametrize("dependency_log", [True, False])
    def test_rebuilds_an_object_another_build_overwrote(self, dependency_log):
        # Two builds that merely share an object path, one compiling {a}, the
        # other {a, b}, still have to share the log entry for that object. If
        # each got a log of its own, rerunning the first would find its own
        # command recorded and leave the second build's object in place.
        obj_suffix = ".obj" if IS_WINDOWS else ".o"
        writer = torch.utils.cpp_extension._write_ninja_file
        with tempfile.TemporaryDirectory() as root:
            shared = os.path.abspath(os.path.join(root, "temp.shared"))
            os.makedirs(shared)
            both = self._write_ninja_sources(root, "ext", count=2)
            objects = [os.path.join(shared, f"ext_{i}" + obj_suffix) for i in range(2)]

            def write_ninja(*args, **kwargs):
                writer(*args, **kwargs)
                if not dependency_log:
                    # Reproduce rules without dependency logs (the ROCm and HIP
                    # compile rules, device-link and link) using a CPU compiler.
                    path = kwargs["path"]
                    with open(path) as build_file:
                        lines = build_file.readlines()
                    with open(path, "w") as build_file:
                        build_file.writelines(
                            line
                            for line in lines
                            if not line.strip().startswith("deps =")
                        )

            def compile_first_only(mode):
                self._compile_objects_into(
                    both[:1], objects[:1], shared, BASE_CFLAGS + [f"-DMODE={mode}"]
                )
                with open(objects[0], "rb") as compiled:
                    return compiled.read()

            with mock.patch.object(
                torch.utils.cpp_extension, "_write_ninja_file", write_ninja
            ):
                alone = compile_first_only(1)
                # A wider build overwrites the shared object with other flags.
                self._compile_objects_into(
                    both, objects, shared, BASE_CFLAGS + ["-DMODE=2"]
                )
                with open(objects[0], "rb") as compiled:
                    self.assertNotEqual(alone, compiled.read())
                # The narrow build must take its own object back.
                self.assertEqual(alone, compile_first_only(1))
                # Rerunning it unchanged must not rebuild the object.
                timestamp = os.stat(objects[0]).st_mtime_ns
                self.assertEqual(alone, compile_first_only(1))
                self.assertEqual(timestamp, os.stat(objects[0]).st_mtime_ns)


class TestRocmDlinkArgs(common.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dlink_link_flags(self):
        device_opts = ["-O2", "-Xarch_device", "-O0", "--offload-compress"]
        device_opts += ["--offload-arch=gfx942"]
        cases = [
            (
                [
                    "-O2",
                    "--offload-arch=gfx942",
                    "--no-offload-new-driver",
                    "-fgpu-rdc",
                ],
                ["-O2", "--offload-arch=gfx942", "--no-offload-new-driver"],
            ),
            # Device code is generated at the rdc link, so it needs a debug build's -O0 -g.
            (
                ["-O0", "-g", "--offload-arch=gfx942", "-fgpu-rdc", "-DFOO"],
                ["-O0", "-g", "--offload-arch=gfx942"],
            ),
            # Option values and look-alike options are not optimization or debug flags.
            (
                ["-O3", "-Xarch_host", "-O0", "-gen-cdb-fragment-path", "/tmp/cdb"]
                + ["-mllvm", "-gpsize=0", "--offload-arch=gfx942"],
                ["-O3", "--offload-arch=gfx942"],
            ),
            (["--amdgpu-target=gfx90a"], ["--amdgpu-target=gfx90a"]),
            (["--no-offload-arch=gfx90a"], ["--no-offload-arch=gfx90a"]),
            # Device-only options also shape the device code generated at the link.
            (device_opts, device_opts),
            # No user arch: all PYTORCH_ROCM_ARCH defaults; driver toggles keep their order.
            (
                ["-O2", "--offload-new-driver", "--no-offload-new-driver"],
                ["-O2", "--offload-new-driver", "--no-offload-new-driver"]
                + ["--offload-arch=gfx90a", "--offload-arch=gfx942"],
            ),
        ]
        with mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx90a;gfx942"}):
            for nvcc_flags, expected in cases:
                with self.subTest(nvcc_flags=nvcc_flags):
                    self.assertEqual(_get_rocm_dlink_link_flags(nvcc_flags), expected)

    def test_dlink_on_windows_rocm_raises(self):
        with (
            mock.patch.object(torch.utils.cpp_extension, "IS_HIP_EXTENSION", True),
            mock.patch.object(torch.utils.cpp_extension, "IS_WINDOWS", True),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "not supported for ROCm extensions on Windows"
            ):
                torch.utils.cpp_extension.CUDAExtension("x", ["x.cpp"], dlink=True)

    def _rocm_cuda_extension(self, sources=("x.cpp",), **kwargs):
        # CUDAExtension as on Linux ROCm, without needing a ROCm install.
        with (
            mock.patch.object(torch.utils.cpp_extension, "IS_HIP_EXTENSION", True),
            mock.patch.object(torch.utils.cpp_extension, "IS_WINDOWS", False),
            mock.patch.object(
                torch.utils.cpp_extension, "library_paths", return_value=[]
            ),
            mock.patch.object(
                torch.utils.cpp_extension, "include_paths", return_value=[]
            ),
            mock.patch("torch.utils.hipify.hipify_python.hipify", return_value={}),
            mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx942"}),
        ):
            return torch.utils.cpp_extension.CUDAExtension("x", list(sources), **kwargs)

    def test_rocm_cuda_extension_keeps_source_order(self):
        # The link order must not depend on the hash seed (#207065).
        ext = self._rocm_cuda_extension(sources=["b.cpp", "a.cpp", "b.cpp"])
        self.assertEqual(ext.sources, ["b.cpp", "a.cpp"])

    def test_rocm_arch_flags_sorted(self):
        # The arch order goes into build.ninja (#207065).
        archs = ["gfx1201:xnack-", "gfx1036", "gfx1201"]
        props = [mock.Mock(gcnArchName=a) for a in archs]
        with (
            mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": ""}),
            mock.patch("torch.cuda.device_count", return_value=len(props)),
            mock.patch("torch.cuda.get_device_properties", side_effect=props),
        ):
            flags = torch.utils.cpp_extension._get_rocm_arch_flags()
        self.assertEqual(
            flags, ["--offload-arch=gfx1036", "--offload-arch=gfx1201", "-fno-gpu-rdc"]
        )

    def test_dlink_cuda_extension_args(self):
        nvcc = [
            "-O2",
            "-rdc=true",
            "-dc",
            "-rdc",
            "true",
            "-dlto",
            "-dlink",
            "--device-link",
        ]
        args = {"cxx": [], "nvcc": list(nvcc), "nvcc_dlink": ["-dlto"]}
        with self.assertLogs("torch.utils.cpp_extension", level="WARNING") as logs:
            ext = self._rocm_cuda_extension(dlink=True, extra_compile_args=args)
        # nvcc's rdc/dlink flags are dropped and nvcc_dlink is ignored with a warning,
        # without changing the caller's args.
        self.assertEqual(ext.extra_compile_args["nvcc"], ["-O2", "-fgpu-rdc"])
        self.assertNotIn("nvcc_dlink", ext.extra_compile_args)
        self.assertTrue(any("Ignoring nvcc_dlink flags" in o for o in logs.output))
        self.assertEqual(args, {"cxx": [], "nvcc": nvcc, "nvcc_dlink": ["-dlto"]})
        # A list of args applies to both compilers.
        ext = self._rocm_cuda_extension(dlink=True, extra_compile_args=["-g"])
        self.assertEqual(
            ext.extra_compile_args, {"cxx": ["-g"], "nvcc": ["-g", "-fgpu-rdc"]}
        )
        # dlink_libraries alone turns on dlink.
        ext = self._rocm_cuda_extension(dlink_libraries=["dlink_lib"])
        self.assertIn("dlink_lib", ext.libraries)
        self.assertIn("-fgpu-rdc", ext.extra_compile_args["nvcc"])
        self.assertIn(torch.utils.cpp_extension._ROCM_DLINK_MARKER, ext.extra_link_args)

    @unittest.skipIf(IS_WINDOWS, "unix compiler only")
    def test_build_extensions_adds_dlink_link_flags(self):
        from setuptools import Distribution
        from setuptools._distutils.ccompiler import new_compiler  # codespell:ignore
        from setuptools.command.build_ext import build_ext

        cpp_ext = torch.utils.cpp_extension

        def build(extensions):
            cmd = cpp_ext.BuildExtension(Distribution({"ext_modules": extensions}))
            cmd.ensure_finalized()
            cmd.compiler = new_compiler(compiler="unix")
            # build_extensions extends src_extensions in place; keep that off the class list.
            cmd.compiler.src_extensions = list(cmd.compiler.src_extensions)
            with (
                mock.patch.object(cpp_ext, "IS_HIP_EXTENSION", True),
                mock.patch.object(cmd, "_check_abi", return_value=("c++", None)),
                mock.patch.object(build_ext, "build_extensions") as base_build,
                mock.patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": "gfx90a"}),
            ):
                cmd.build_extensions()
            base_build.assert_called_once()
            return cmd

        # Making the Extension in setup.py must not query the GPUs for archs.
        with mock.patch.object(cpp_ext, "_get_rocm_arch_flags") as arch_flags:
            ext = self._rocm_cuda_extension(
                dlink=True, extra_compile_args={"cxx": [], "nvcc": []}
            )
        arch_flags.assert_not_called()
        # Arch flags changed after the Extension was made still reach the link.
        ext_user_arch = self._rocm_cuda_extension(
            dlink=True, extra_compile_args={"cxx": [], "nvcc": []}
        )
        ext_user_arch.extra_compile_args["nvcc"].append("--offload-arch=gfx942")
        cmd = build([ext, ext_user_arch])
        dlink_args = ["-fgpu-rdc", "--hip-link", cpp_ext._ROCM_DLINK_MARKER]
        self.assertEqual(ext.extra_link_args, dlink_args + ["--offload-arch=gfx90a"])
        self.assertEqual(
            ext_user_arch.extra_link_args, dlink_args + ["--offload-arch=gfx942"]
        )
        self.assertIn("link", vars(cmd.compiler))  # hipcc link wrapper installed
        # Builds without dlink extensions keep the compiler's own link.
        cmd = build([cpp_ext.CppExtension("y", ["y.cpp"])])
        self.assertNotIn("link", vars(cmd.compiler))

    @unittest.skipIf(IS_WINDOWS, "unix compiler only")
    def test_hip_dlink_link_uses_hipcc(self):
        from setuptools._distutils.ccompiler import new_compiler  # codespell:ignore

        compiler = new_compiler(compiler="unix")
        # A launcher in front of the compiler, as with CXX="ccache g++".
        for attr in ("compiler_cxx", "linker_exe", "linker_exe_cxx"):
            setattr(compiler, attr, ["ccache", "g++"])
        for attr in ("linker_so", "linker_so_cxx"):
            setattr(compiler, attr, ["ccache", "g++", "-shared"])
        cmds = []
        compiler.spawn = lambda cmd, **kwargs: cmds.append(cmd)
        with mock.patch.object(
            torch.utils.cpp_extension, "_get_hipcc_path", return_value="/rocm/bin/hipcc"
        ):
            torch.utils.cpp_extension._wrap_hip_dlink_link(compiler)
            with tempfile.TemporaryDirectory() as d:
                marker = torch.utils.cpp_extension._ROCM_DLINK_MARKER
                for name, post in (
                    ("dlink", ["-fgpu-rdc", "--hip-link", marker]),
                    ("plain", []),
                    # Passing --hip-link alone does not opt in to the hipcc link.
                    ("own_hip_link", ["--hip-link"]),
                ):
                    compiler.link_shared_object(
                        ["a.o"],
                        os.path.join(d, f"{name}.so"),
                        extra_postargs=post,
                        target_lang="c++",
                    )
        dlink_cmd, plain_cmd, own_hip_link_cmd = cmds
        self.assertEqual(dlink_cmd[0], "/rocm/bin/hipcc")
        self.assertNotIn("g++", dlink_cmd)
        self.assertNotIn("ccache", dlink_cmd)
        self.assertIn("--hip-link", dlink_cmd)
        self.assertIn("-shared", dlink_cmd)
        self.assertNotIn(marker, dlink_cmd)
        self.assertEqual(plain_cmd[:2], ["ccache", "g++"])
        self.assertEqual(own_hip_link_cmd[:2], ["ccache", "g++"])
        self.assertIn("--hip-link", own_hip_link_cmd)
        self.assertEqual(compiler.compiler_cxx, ["ccache", "g++"])


@unittest.skipIf(not TEST_XPU, "XPU not found")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCppExtensionJITXPU(_TestCppExtensionJITBase):
    hw_classification = HardwareClassification.XPU

    def _test_jit_xpu_extension(self, extra_sycl_cflags):
        # randomizing extension name and names of extension methods
        # for the case when we test building few extensions in a row
        # using this function
        rand = "".join(random.sample(string.ascii_letters, 5))
        name = f"torch_test_xpu_extension_{rand}"
        temp_dir = tempfile.mkdtemp()
        try:
            with open("cpp_extensions/xpu_extension.sycl") as f:
                text = f.read()
                for fn in ["sigmoid_add", "SigmoidAddKernel"]:
                    text = text.replace(fn, f"{fn}_{rand}")

            sycl_file = f"{temp_dir}/xpu_extension.sycl"
            with open(sycl_file, "w") as f:
                f.write(text)

            module = torch.utils.cpp_extension.load(
                name=name,
                sources=[sycl_file],
                extra_sycl_cflags=extra_sycl_cflags,
                verbose=True,
                build_directory=temp_dir,
            )

            x = torch.zeros(100, device="xpu", dtype=torch.float32)
            y = torch.zeros(100, device="xpu", dtype=torch.float32)

            method = f"sigmoid_add_{rand}"
            self.assertTrue(hasattr(module, method))
            z = getattr(module, method)(x, y).cpu()

            # 2 * sigmoid(0) = 2 * 0.5 = 1
            self.assertEqual(z, torch.ones_like(z))
        finally:
            if IS_WINDOWS:
                # rmtree returns permission error: [WinError 5] Access is denied
                # on Windows, this is a workaround
                subprocess.run(["rd", "/s", "/q", temp_dir], stdout=subprocess.PIPE)
            else:
                shutil.rmtree(temp_dir)

    def test_jit_xpu_extension(self):
        # NOTE: this test can be affected by setting TORCH_XPU_ARCH_LIST
        self._test_jit_xpu_extension(extra_sycl_cflags=[])

    def test_jit_xpu_archlists(self):
        # NOTE: in this test we explicitly test few different options
        # for TORCH_XPU_ARCH_LIST. Setting TORCH_XPU_ARCH_LIST in the
        # environment before the test won't affect it.
        cases = [
            {
                # Testing JIT compilation
                "archlist": "",
                "extra_sycl_cflags": [],
            },
            {
                # Testing JIT + AOT (full torch AOT arch list)
                # NOTE: default cpp extension AOT arch list might be reduced
                # from the full list
                "archlist": ",".join(torch.xpu.get_arch_list()),
                "extra_sycl_cflags": [],
            },
            {
                # Testing AOT (full torch AOT arch list)
                # NOTE: default cpp extension AOT arch list might be reduced
                # from the full list
                "archlist": ",".join(torch.xpu.get_arch_list()),
                # below excludes spir64 target responsible for JIT
                "extra_sycl_cflags": ["-fsycl-targets=spir64_gen"],
            },
        ]
        old_envvar = os.environ.get("TORCH_XPU_ARCH_LIST", None)
        try:
            for c in cases:
                os.environ["TORCH_XPU_ARCH_LIST"] = c["archlist"]
                self._test_jit_xpu_extension(extra_sycl_cflags=c["extra_sycl_cflags"])
        finally:
            if old_envvar is None:
                os.environ.pop("TORCH_XPU_ARCH_LIST")
            else:
                os.environ["TORCH_XPU_ARCH_LIST"] = old_envvar

    def test_inline_jit_compile_extension_xpu(self):
        sycl_source = """
        #include <c10/xpu/XPUStream.h>

        class CosAddKernel {
        public:
          void operator()(const sycl::nd_item<3> &item_ct1) const {
            const int index = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                              item_ct1.get_local_id(2);
            if (index < size) {
              output[index] = cosf(x[index]) + cosf(y[index]);
            }
          }
          CosAddKernel(const float* _x, const float* _y, float* _output, int _size):
            x(_x),
            y(_y),
            output(_output),
            size(_size)
          {}
        private:
          const float* x;
          const float* y;
          float* output;
          int size;
        };

        void cos_add_kernel(
            const float* x,
            const float* y,
            float* output,
            int size) {
          CosAddKernel krn(x, y, output, size);
          const int threads = 1024;
          const int blocks = (size + threads - 1) / threads;

          sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();
          queue.submit([&](sycl::handler &cgh) {
              cgh.parallel_for<CosAddKernel>(
                  sycl::nd_range<3>(
                      sycl::range<3>(1, 1, blocks) * sycl::range<3>(1, 1, threads),
                      sycl::range<3>(1, 1, threads)),
              krn);
          });
        }

        torch::Tensor cos_add(torch::Tensor x, torch::Tensor y) {
          auto output = torch::zeros_like(x);
          const int threads = 1024;
          const int blocks = (output.numel() + threads - 1) / threads;
          cos_add_kernel(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), output.numel());
          return output;
        }
        """

        # Here, the C++ source need only declare the function signature.
        cpp_source = "torch::Tensor cos_add(torch::Tensor x, torch::Tensor y);"

        module = torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension_xpu",
            cpp_sources=cpp_source,
            sycl_sources=sycl_source,
            functions=["cos_add"],
            verbose=True,
        )

        self.assertEqual(module.cos_add.__doc__.split("\n")[2], "cos_add")

        x = torch.randn(4, 4, device="xpu", dtype=torch.float32)
        y = torch.randn(4, 4, device="xpu", dtype=torch.float32)

        z = module.cos_add(x, y)
        self.assertEqual(z, x.cos() + y.cos())


@unittest.skipIf(not TEST_MPS, "MPS not found")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCppExtensionJITMPS(_TestCppExtensionJITBase):
    hw_classification = HardwareClassification.MPS

    def test_mps_extension(self):
        module = torch.utils.cpp_extension.load(
            name="torch_test_mps_extension",
            sources=[
                "cpp_extensions/mps_extension.mm",
            ],
            verbose=True,
            keep_intermediates=False,
        )

        tensor_length = 100000
        x = torch.randn(tensor_length, device="cpu", dtype=torch.float32)
        y = torch.randn(tensor_length, device="cpu", dtype=torch.float32)

        cpu_output = module.get_cpu_add_output(x, y)
        mps_output = module.get_mps_add_output(x.to("mps"), y.to("mps"))

        self.assertEqual(cpu_output, mps_output.to("cpu"))

        # Regression test for https://github.com/pytorch/pytorch/issues/163721
        lib = torch.mps.compile_shader("void kernel noop(device float *x) {}")
        lib.noop(mps_output)
        module.mps_add_one_new_context(mps_output)
        self.assertEqual(cpu_output + 1.0, mps_output.to("cpu"))


@unittest.skipIf(not (TEST_CUDA or TEST_ROCM), "CUDA not found")
@torch.testing._internal.common_utils.markDynamoStrictTest
class TestCppExtensionJITCUDA(_TestCppExtensionJITBase):
    hw_classification = HardwareClassification.CUDA

    def test_jit_cuda_extension(self):
        # NOTE: The name of the extension must equal the name of the module.
        module = torch.utils.cpp_extension.load(
            name="torch_test_cuda_extension",
            sources=[
                "cpp_extensions/cuda_extension.cpp",
                "cpp_extensions/cuda_extension.cu",
            ],
            extra_cuda_cflags=["-O2"],
            verbose=True,
            keep_intermediates=False,
        )

        x = torch.zeros(100, device="cuda", dtype=torch.float32)
        y = torch.zeros(100, device="cuda", dtype=torch.float32)

        z = module.sigmoid_add(x, y).cpu()

        # 2 * sigmoid(0) = 2 * 0.5 = 1
        self.assertEqual(z, torch.ones_like(z))

    def _run_jit_cuda_archflags(self, flags, expected):
        # Compile an extension with given `flags`
        def _check_cuobjdump_output(expected_values, is_ptx=False):
            elf_or_ptx = "--list-ptx" if is_ptx else "--list-elf"
            lib_ext = ".pyd" if IS_WINDOWS else ".so"
            # Note, .extension name may include _v1, _v2, so first find exact name
            ext_filename = glob.glob(
                os.path.join(temp_dir, "cudaext_archflag*" + lib_ext)
            )[0]
            command = ["cuobjdump", elf_or_ptx, ext_filename]
            p = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            output, err = p.communicate()
            output = output.decode("ascii")
            err = err.decode("ascii")

            if not p.returncode == 0 or not err == "":
                raise AssertionError(
                    f"Flags: {flags}\nReturncode: {p.returncode}\nStderr: {err}\n"
                    f"Output: {output} "
                )

            actual_arches = sorted(re.findall(r"sm_\d+", output))
            expected_arches = sorted(
                ["sm_" + xx.replace("121", "120") for xx in expected_values]
            )
            self.assertEqual(
                actual_arches,
                expected_arches,
                msg=f"Flags: {flags},  Actual: {actual_arches},  Expected: {expected_arches}\n"
                f"Stderr: {err}\nOutput: {output}",
            )

        temp_dir = tempfile.mkdtemp()
        old_envvar = os.environ.get("TORCH_CUDA_ARCH_LIST", None)
        try:
            os.environ["TORCH_CUDA_ARCH_LIST"] = flags

            params = {
                "name": "cudaext_archflags",
                "sources": [
                    "cpp_extensions/cuda_extension.cpp",
                    "cpp_extensions/cuda_extension.cu",
                ],
                "extra_cuda_cflags": ["-O2"],
                "verbose": True,
                "build_directory": temp_dir,
            }

            if IS_WINDOWS:
                p = mp.Process(target=torch.utils.cpp_extension.load, kwargs=params)

                # Compile and load the test CUDA arch in a different Python process to avoid
                # polluting the current one and causes test_jit_cuda_extension to fail on
                # Windows. There is no clear way to unload a module after it has been imported
                # and torch.utils.cpp_extension.load builds and loads the module in one go.
                # See https://github.com/pytorch/pytorch/issues/61655 for more details
                p.start()
                p.join()
            else:
                torch.utils.cpp_extension.load(**params)

            # Expected output for --list-elf:
            #   ELF file    1: cudaext_archflags.1.sm_61.cubin
            #   ELF file    2: cudaext_archflags.2.sm_52.cubin
            _check_cuobjdump_output(expected[0])
            if expected[1] is not None:
                # Expected output for --list-ptx:
                #   PTX file    1: cudaext_archflags.1.sm_61.ptx
                _check_cuobjdump_output(expected[1], is_ptx=True)
        finally:
            if IS_WINDOWS:
                # rmtree returns permission error: [WinError 5] Access is denied
                # on Windows, this is a word-around
                subprocess.run(["rm", "-rf", temp_dir], stdout=subprocess.PIPE)
            else:
                shutil.rmtree(temp_dir)

            if old_envvar is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST")
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = old_envvar

    @unittest.skipIf(not TEST_CUDA, "CUDA not found")
    @unittest.skipIf(TEST_ROCM, "disabled on rocm")
    def test_jit_cuda_archflags(self):
        # Test a number of combinations:
        #   - the default for the machine we're testing on
        #   - Separators, can be ';' (most common) or ' '
        #   - Architecture names
        #   - With/without '+PTX'

        n = torch.cuda.device_count()
        capabilities = {torch.cuda.get_device_capability(i) for i in range(n)}
        # expected values is length-2 tuple: (list of ELF, list of PTX)
        # note: there should not be more than one PTX value
        archflags = {
            "": (
                [f"{capability[0]}{capability[1]}" for capability in capabilities],
                None,
            ),
        }
        archflags["7.5+PTX"] = (["75"], ["75"])
        major, minor = map(int, torch.version.cuda.split(".")[:2])
        if major == 12 and minor <= 9:
            # Compute capability <= 7.0 is only supported up to CUDA 12.9
            archflags["Maxwell+Tegra;6.1"] = (["53", "61"], None)
            archflags["Volta"] = (["70"], ["70"])
            archflags["5.0;6.0+PTX;7.0;7.5"] = (["50", "60", "70", "75"], ["60"])

        for flags, expected in archflags.items():
            try:
                self._run_jit_cuda_archflags(flags, expected)
            except RuntimeError as e:
                # Using the device default (empty flags) may fail if the device is newer than the CUDA compiler
                # This raises a RuntimeError with a specific message which we explicitly ignore here
                if not flags and "Error building" in str(e):
                    pass
                else:
                    raise
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                # Ignore any error, e.g. unsupported PTX code on current device
                # to avoid errors from here leaking into other tests
                pass

    @unittest.skipIf(not TEST_CUDA, "CUDA not found")
    def test_cuda_arch_flags_non_default_gencode(self):
        user_arch_flags = ["-gencode=arch=compute_86,code=sm_86"]
        result = _get_cuda_arch_flags(user_arch_flags)

        self.assertEqual(
            len(result),
            0,
            f"User arch flags should prevent default generation. "
            f"Expected: [], Got: {result}",
        )

    @unittest.skipIf(not TEST_CUDA, "CUDA not found")
    def test_cuda_arch_flags_default_gencode(self):
        default_flags = _get_cuda_arch_flags()
        self.assertGreater(
            len(default_flags), 0, "No args should generate default flags"
        )

        non_arch_flags = _get_cuda_arch_flags(["-O2", "--use-fast-math"])
        self.assertGreater(
            len(non_arch_flags), 0, "Non-arch flags should still generate defaults"
        )

        empty_flags = _get_cuda_arch_flags([])
        self.assertGreater(
            len(empty_flags), 0, "Empty list should generate default flags"
        )

    @unittest.skipIf(not TEST_CUDNN, "CuDNN not found")
    @unittest.skipIf(TEST_ROCM, "Not supported on ROCm")
    def test_jit_cudnn_extension(self):
        # implementation of CuDNN ReLU
        if IS_WINDOWS:
            extra_ldflags = ["cudnn.lib"]
        else:
            extra_ldflags = ["-lcudnn"]
        module = torch.utils.cpp_extension.load(
            name="torch_test_cudnn_extension",
            sources=["cpp_extensions/cudnn_extension.cpp"],
            extra_ldflags=extra_ldflags,
            verbose=True,
            with_cuda=True,
        )

        x = torch.randn(100, device="cuda", dtype=torch.float32)
        y = torch.zeros(100, device="cuda", dtype=torch.float32)
        module.cudnn_relu(x, y)  # y=relu(x)
        self.assertEqual(torch.nn.functional.relu(x), y)
        with self.assertRaisesRegex(RuntimeError, "same size"):
            y_incorrect = torch.zeros(20, device="cuda", dtype=torch.float32)
            module.cudnn_relu(x, y_incorrect)

    @unittest.skip("Temporarily disabled")
    def test_inline_jit_compile_extension_cuda(self):
        cuda_source = """
        __global__ void cos_add_kernel(
            const float* __restrict__ x,
            const float* __restrict__ y,
            float* __restrict__ output,
            const int size) {
          const auto index = blockIdx.x * blockDim.x + threadIdx.x;
          if (index < size) {
            output[index] = __cosf(x[index]) + __cosf(y[index]);
          }
        }

        torch::Tensor cos_add(torch::Tensor x, torch::Tensor y) {
          auto output = torch::zeros_like(x);
          const int threads = 1024;
          const int blocks = (output.numel() + threads - 1) / threads;
          cos_add_kernel<<<blocks, threads>>>(x.data<float>(), y.data<float>(), output.data<float>(), output.numel());
          return output;
        }
        """

        # Here, the C++ source need only declare the function signature.
        cpp_source = "torch::Tensor cos_add(torch::Tensor x, torch::Tensor y);"

        module = torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension_cuda",
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            functions=["cos_add"],
            verbose=True,
        )

        self.assertEqual(module.cos_add.__doc__.split("\n")[2], "cos_add")

        x = torch.randn(4, 4, device="cuda", dtype=torch.float32)
        y = torch.randn(4, 4, device="cuda", dtype=torch.float32)

        z = module.cos_add(x, y)
        self.assertEqual(z, x.cos() + y.cos())

    @unittest.skip("Temporarily disabled")
    def test_inline_jit_compile_custom_op_cuda(self):
        cuda_source = """
        __global__ void cos_add_kernel(
            const float* __restrict__ x,
            const float* __restrict__ y,
            float* __restrict__ output,
            const int size) {
          const auto index = blockIdx.x * blockDim.x + threadIdx.x;
          if (index < size) {
            output[index] = __cosf(x[index]) + __cosf(y[index]);
          }
        }

        torch::Tensor cos_add(torch::Tensor x, torch::Tensor y) {
          auto output = torch::zeros_like(x);
          const int threads = 1024;
          const int blocks = (output.numel() + threads - 1) / threads;
          cos_add_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), output.numel());
          return output;
        }
        """

        # Here, the C++ source need only declare the function signature.
        cpp_source = """
           #include <torch/library.h>
           torch::Tensor cos_add(torch::Tensor x, torch::Tensor y);

           TORCH_LIBRARY(inline_jit_extension_custom_op_cuda, m) {
             m.def("cos_add", cos_add);
           }
        """

        torch.utils.cpp_extension.load_inline(
            name="inline_jit_extension_custom_op_cuda",
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            verbose=True,
            is_python_module=False,
        )

        x = torch.randn(4, 4, device="cuda", dtype=torch.float32)
        y = torch.randn(4, 4, device="cuda", dtype=torch.float32)

        z = torch.ops.inline_jit_extension_custom_op_cuda.cos_add(x, y)
        self.assertEqual(z, x.cos() + y.cos())

    @unittest.skip("Temporarily disabled")
    def test_half_support(self):
        """
        Checks for an issue with operator< ambiguity for half when certain
        THC headers are included.

        See https://github.com/pytorch/pytorch/pull/10301#issuecomment-416773333
        for the corresponding issue.
        """
        cuda_source = """
        template<typename T, typename U>
        __global__ void half_test_kernel(const T* input, U* output) {
            if (input[0] < input[1] || input[0] >= input[1]) {
                output[0] = 123;
            }
        }

        torch::Tensor half_test(torch::Tensor input) {
            auto output = torch::empty(1, input.options().dtype(torch::kFloat));
            AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "half_test", [&] {
                half_test_kernel<scalar_t><<<1, 1>>>(
                    input.data<scalar_t>(),
                    output.data<float>());
            });
            return output;
        }
        """

        module = torch.utils.cpp_extension.load_inline(
            name="half_test_extension",
            cpp_sources="torch::Tensor half_test(torch::Tensor input);",
            cuda_sources=cuda_source,
            functions=["half_test"],
            verbose=True,
        )

        x = torch.randn(3, device="cuda", dtype=torch.half)
        result = module.half_test(x)
        self.assertEqual(result[0], 123)

    def test_cpp_frontend_module_python_inter_op_with_cuda(self):
        extension = torch.utils.cpp_extension.load(
            name="cpp_frontend_extension",
            sources="cpp_extensions/cpp_frontend_extension.cpp",
            verbose=True,
        )

        net = extension.Net(5, 2)
        for p in net.parameters():
            self.assertTrue(p.device.type == "cpu")
        cpu_parameters = [p.clone() for p in net.parameters()]

        device = torch.device("cuda", 0)
        net.to(device)

        for i, p in enumerate(net.parameters()):
            self.assertTrue(p.device.type == "cuda")
            self.assertTrue(p.device.index == 0)
            self.assertEqual(cpu_parameters[i], p)

        net.cpu()
        net.add_new_parameter("a", torch.eye(5))
        net.add_new_parameter("b", torch.eye(5))
        net.add_new_buffer("c", torch.eye(5))
        net.add_new_buffer("d", torch.eye(5))
        net.add_new_submodule("fc2")
        net.add_new_submodule("fc3")

        for p in net.parameters():
            self.assertTrue(p.device.type == "cpu")

        net.cuda()

        for p in net.parameters():
            self.assertTrue(p.device.type == "cuda")

    def test_cuda_pluggable_allocator_include(self):
        """
        This method creates a minimal example to replicate the apex setup.py to build nccl_allocator extension
        """

        # the cpp source includes CUDAPluggableAllocator and has an empty exported function
        cpp_source = """
                #include <torch/csrc/cuda/CUDAPluggableAllocator.h>
                #include <torch/extension.h>
                int get_nccl_allocator() {
                    return 0;
                }
                PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
                    m.def("get_nccl_allocator", []() { return get_nccl_allocator(); });
                }
                """

        build_dir = tempfile.mkdtemp()
        src_path = os.path.join(build_dir, "NCCLAllocator.cpp")

        with open(src_path, mode="w") as f:
            f.write(cpp_source)

        # initially success is false
        success = False
        try:
            # try to build the module
            torch.utils.cpp_extension.load(
                name="nccl_allocator",
                sources=src_path,
                verbose=True,
                with_cuda=True,
            )
            # set success as true if built successfully
            success = True
        except Exception as e:
            print(f"Failed to load the module: {e}")

        # test if build was successful
        self.assertEqual(success, True)


if __name__ == "__main__":
    common.run_tests()
