# Owner(s): ["module: inductor"]
import contextlib
import copy
import dataclasses
import functools
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from collections.abc import Callable
from pathlib import Path
from unittest import mock

from parameterized import parameterized_class

import torch
import torch._inductor.config
from torch._inductor.codecache import get_kernel_bin_format, WritableTempFile
from torch._inductor.cpp_builder import CppBuilder
from torch._inductor.package import load_package, package_aoti
from torch._inductor.test_case import TestCase
from torch._inductor.utils import fresh_cache
from torch.export import Dim
from torch.export.experimental import _ExportPackage
from torch.export.pt2_archive._package import (
    AOTICompiledModel,
    load_pt2,
    load_weights_to_pt2_contents,
    PT2ArchiveWriter,
)
from torch.testing._internal.common_cuda import requires_triton_ptxas_compat
from torch.testing._internal.common_utils import (
    add_skip_condition,
    HardwareClassification,
    IS_FBCODE,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU
from torch.utils import _pytree as pytree


def standalone_run_env() -> dict[str, str]:
    # Initializing the GPU here makes ROCm setenv() ROCPROFILER_REGISTER_LIBRARY to
    # the profiler lib it loaded. os.environ never sees it, but subprocesses inherit
    # it, and a child that resolves that lib to a different path -- cmake and torch
    # can pick different ROCm trees -- aborts with SIGABRT before main(). Rebuilding
    # from os.environ drops it.
    env = os.environ.copy()
    env.pop("ROCPROFILER_REGISTER_LIBRARY", None)
    return env


def skipif(predicate: Callable[[str, bool], bool], reason: str):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            if predicate(self.device, self.package_cpp_only):
                self.skipTest(reason)
            return func(self, *args, **kwargs)

        add_skip_condition(
            wrapper,
            lambda cls: predicate(cls.device, cls.package_cpp_only),
            reason,
        )
        return wrapper

    return decorator


def compile(
    model,
    args,
    kwargs=None,
    *,
    dynamic_shapes=None,
    package_path=None,
    inductor_configs=None,
) -> AOTICompiledModel:
    ep = torch.export.export(
        model,
        args,
        kwargs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
    )
    package_path = torch._inductor.aoti_compile_and_package(
        ep, package_path=package_path, inductor_configs=inductor_configs
    )  # type: ignore[arg-type]
    loaded = load_package(package_path)
    return loaded


@unittest.skipIf(sys.platform == "darwin", "No CUDA on MacOS")
@parameterized_class(
    [
        {
            "device": "cpu",
            "package_cpp_only": False,
            "hw_classification": HardwareClassification.CPU,
        },
    ]
    + (
        [
            # FIXME: AssertionError: AOTInductor compiled library does not exist at
            {
                "device": "cpu",
                "package_cpp_only": True,
                "hw_classification": HardwareClassification.CPU,
            }
        ]
        if not IS_FBCODE
        else []
    )
    + (
        [
            {
                "device": GPU_TYPE,
                "package_cpp_only": False,
                "hw_classification": HardwareClassification.ACCELERATOR,
            },
            {
                "device": GPU_TYPE,
                "package_cpp_only": True,
                "hw_classification": HardwareClassification.ACCELERATOR,
            },
        ]
        if sys.platform != "darwin"
        else []
    ),
    class_name_func=lambda cls,
    _,
    params: f"{cls.__name__}{'Cpp' if params['package_cpp_only'] else ''}_{params['device']}",
)
class TestAOTInductorPackage(TestCase):
    def check_model(
        self: TestCase,
        model,
        example_inputs,
        inductor_configs=None,
        dynamic_shapes=None,
        atol=None,
        rtol=None,
    ) -> AOTICompiledModel:
        with torch.no_grad():
            torch.manual_seed(0)
            model = model.to(self.device)
            ref_model = copy.deepcopy(model)
            ref_inputs = copy.deepcopy(example_inputs)
            expected = ref_model(*ref_inputs)

            inductor_configs = inductor_configs or {}
            inductor_configs["aot_inductor.package_cpp_only"] = self.package_cpp_only

            torch.manual_seed(0)
            with WritableTempFile(suffix=".pt2") as f:
                compiled_model = compile(
                    model,
                    example_inputs,
                    dynamic_shapes=dynamic_shapes,
                    inductor_configs=inductor_configs,
                    package_path=f.name,
                )

            actual = compiled_model(*example_inputs)

        self.assertEqual(actual, expected, atol=atol, rtol=rtol)
        return compiled_model

    def check_package_cpp_only(self: TestCase) -> None:
        """
        Check if cmake and make are available.
        Skip self.package_cpp_only=False tests
        """
        if not self.package_cpp_only:
            raise unittest.SkipTest("Only meant to test cpp package")
        if shutil.which("cmake") is None:
            raise unittest.SkipTest("cmake is not available")
        if shutil.which("make") is None:
            raise unittest.SkipTest("make is not available")

    def cmake_compile_and_run(self, base_dir):
        custom_env = os.environ.copy()
        custom_env["CMAKE_PREFIX_PATH"] = ":".join(
            [torch.utils.cmake_prefix_path]
            + os.environ.get("CMAKE_PREFIX_PATH", "").split(":")
        )
        build_path = Path(base_dir) / "build"
        build_path.mkdir()
        subprocess.run(
            ["cmake", ".."],
            cwd=build_path,
            env=custom_env,
            check=True,
        )
        subprocess.run(["make"], cwd=build_path, check=True)

        result = subprocess.run(
            ["./build/main"],
            cwd=base_dir,
            check=False,
            capture_output=True,
            text=True,
            env=standalone_run_env(),
        )
        if result.returncode != 0:
            # CalledProcessError would drop stdout/stderr, where the reason lives.
            raise AssertionError(
                f"./build/main exited with {result.returncode}\n"
                f"--- stdout ---\n{result.stdout}\n"
                f"--- stderr ---\n{result.stderr}"
            )

        return result

    def cmake_compile(self, model, example_inputs, options, tmp_dir):
        """
        Exports model, compiles it using AOTInductor, extracts the
        generated files to tmp_dir, and builds the C++ code using CMake and Make.

        Returns:
            - build_path (Path): Path to the CMake build directory containing the compiled binary.
            - tmp_path (Path): Path to the extracted model source directory.
        """
        ep = torch.export.export(model, example_inputs)
        package_path = torch._inductor.aoti_compile_and_package(
            ep, inductor_configs=options
        )
        with (
            zipfile.ZipFile(package_path, "r") as zip_ref,
        ):
            filenames = zip_ref.namelist()
            prefix = filenames[0].split("/")[0]
            zip_ref.extractall(tmp_dir)
            tmp_path = Path(tmp_dir) / prefix / "data" / "aotinductor" / "model"
            self.assertTrue(tmp_path.exists())
            # Create a build directory to run cmake
            build_path = tmp_path / "build"
            self.assertTrue(not build_path.exists())
            build_path.mkdir()
            custom_env = os.environ.copy()
            custom_env["CMAKE_PREFIX_PATH"] = ":".join(
                [torch.utils.cmake_prefix_path]
                + os.environ.get("CMAKE_PREFIX_PATH", "").split(":")
            )
            subprocess.run(
                ["cmake", ".."],
                cwd=build_path,
                env=custom_env,
                check=True,
            )
            subprocess.run(["make"], cwd=build_path, check=True)
        return build_path, tmp_path

    def test_add(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    @skipif(lambda device, package_cpp_only: device != GPU_TYPE, f"requires {GPU_TYPE}")
    def test_int64_floor_divide_tensor_constant_divisor(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest(f"requires {GPU_TYPE}")

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.divisor = torch.tensor(3, dtype=torch.int64)

            def forward(self, x):
                return torch.floor_divide(x, self.divisor)

        example_inputs = (
            torch.tensor([-5, -1, 0, 7, 8], dtype=torch.int64, device=self.device),
        )
        self.check_model(Model(), example_inputs)

    @skipif(
        lambda device, package_cpp_only: device != "cpu" or package_cpp_only,
        "Only needs one CPU Python package variant",
    )
    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_custom_output_type_missing_pytree_registration_error(self):
        if self.device != "cpu" or self.package_cpp_only:
            raise unittest.SkipTest("Only needs one CPU Python package variant")

        @dataclasses.dataclass
        class CustomOutput:
            value: torch.Tensor

        torch.export.register_dataclass(
            CustomOutput,
            serialized_type_name="test_aot_inductor_package.CustomOutput",
        )
        self.addCleanup(pytree._deregister_pytree_node, CustomOutput)
        self.addCleanup(pytree.treespec_loads.cache_clear)

        class Model(torch.nn.Module):
            def forward(self, x):
                return CustomOutput(x + 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            package_path = Path(tmpdir) / "model.pt2"
            example_inputs = (torch.ones(2),)
            ep = torch.export.export(Model(), example_inputs, strict=True)
            torch._inductor.aoti_compile_and_package(
                ep,
                package_path=str(package_path),
            )

            loaded = torch._inductor.aoti_load_package(str(package_path))
            self.assertEqual(loaded(*example_inputs).value, torch.full((2,), 2.0))

            script = f"""
import torch

model = torch._inductor.aoti_load_package({str(package_path)!r})
model(torch.ones(2))
"""
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(
            "import that package before loading this artifact",
            proc.stderr,
            msg=proc.stderr,
        )
        self.assertIn(
            "torch.export.register_dataclass",
            proc.stderr,
            msg=proc.stderr,
        )
        self.assertIn(
            "test_aot_inductor_package.CustomOutput",
            proc.stderr,
            msg=proc.stderr,
        )

    def test_remove_intermediate_files(self):
        # For CUDA, generated cpp files contain absolute path to the generated cubin files.
        # With the package artifact, that cubin path should be overridden at the run time,
        # so removing those intermediate files in this test to verify that.
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )
        model = Model()
        with torch.no_grad():
            torch.manual_seed(0)
            model = model.to(self.device)
            ref_model = copy.deepcopy(model)
            ref_inputs = copy.deepcopy(example_inputs)
            expected = ref_model(*ref_inputs)

            torch.manual_seed(0)
            with WritableTempFile(suffix=".pt2") as f:
                ep = torch.export.export(model, example_inputs, strict=True)
                with fresh_cache():
                    # cubin files are removed when exiting this context
                    package_path = torch._inductor.aoti_compile_and_package(
                        ep,
                        package_path=f.name,
                    )  # type: ignore[arg-type]
                loaded = torch._inductor.aoti_load_package(package_path)
                actual = loaded(*example_inputs)

            self.assertEqual(actual, expected)

    @skipif(
        lambda device, package_cpp_only: device != "cpu" or package_cpp_only,
        "Only needs one CPU Python package variant",
    )
    @unittest.skipIf(
        IS_FBCODE, "Subprocess spawning doesn't work in fbcode Buck environment"
    )
    def test_load_package_removes_extraction_dir(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        with tempfile.TemporaryDirectory() as tmpdir:
            package_path = str(Path(tmpdir) / "model.pt2")
            ep = torch.export.export(Model(), (torch.ones(2),), strict=True)
            torch._inductor.aoti_compile_and_package(ep, package_path=package_path)

            # Load in a fresh process so the loader sees the isolated temp directory.
            extract_root = str(Path(tmpdir) / "extract")
            os.mkdir(extract_root)
            script = f"""
import json
import os
import torch

root = {extract_root!r}
before = sorted(os.listdir(root))
model = torch._inductor.aoti_load_package({package_path!r})
model(torch.ones(2))
loaded = sorted(os.listdir(root))
del model
print(json.dumps([before, loaded, sorted(os.listdir(root))]))
"""
            env = os.environ.copy()
            env.update(TMPDIR=extract_root, TMP=extract_root, TEMP=extract_root)
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        before, loaded, after = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertNotEqual(
            loaded, before, msg="package was not extracted under the temp directory"
        )
        leftover = sorted(set(after) - set(before))
        self.assertFalse(leftover, msg="extraction directory was not removed")

    @skipif(
        lambda device, package_cpp_only: device == "cpu",
        "stream affinity requires an accelerator",
    )
    def test_load_package_with_stream_affinity(self):
        if self.device == "cpu":
            self.skipTest("stream affinity requires an accelerator")

        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = Model().to(self.device)
        example_inputs = (torch.randn(10, 10, device=self.device),)
        expected = model(*example_inputs)
        ep = torch.export.export(model, example_inputs, strict=True)
        package_path = torch._inductor.aoti_compile_and_package(
            ep,
            inductor_configs={
                "aot_inductor.package_cpp_only": self.package_cpp_only,
            },
        )
        loaded = torch._inductor.aoti_load_package(
            package_path,
            num_runners=2,
            use_stream_affinity=True,
        )

        self.assertEqual(loaded(*example_inputs), expected)

    def test_load_package_from_directory(self):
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
        with torch.no_grad():
            model = model.to(self.device)
            ref_model = copy.deepcopy(model)
            ref_inputs = copy.deepcopy(example_inputs)
            expected = ref_model(*ref_inputs)

            with WritableTempFile(suffix=".pt2") as f:
                ep = torch.export.export(model, example_inputs, strict=True)
                package_path = torch._inductor.aoti_compile_and_package(
                    ep,
                    package_path=f.name,
                    inductor_configs={
                        "aot_inductor.package_cpp_only": self.package_cpp_only,
                    },
                )

                # Unzip to a temporary directory
                temp_dir = tempfile.mkdtemp()
                try:
                    with zipfile.ZipFile(package_path, "r") as zip_ref:
                        zip_ref.extractall(temp_dir)

                    # Identify prefix if any (ZipFile.extractall extracts as is)
                    # The loader should be able to load from temp_dir which contains 'data/...'
                    # or 'some_prefix/data/...'

                    with (
                        self.assertNoLogs(
                            "torch._inductor.package.package", level="WARNING"
                        ),
                        self.assertNoLogs(
                            "torch.export.pt2_archive._package", level="WARNING"
                        ),
                    ):
                        loaded = torch._inductor.aoti_load_package(temp_dir)
                    actual = loaded(*example_inputs)
                    self.assertEqual(actual, expected)

                    collision_dir = tempfile.mkdtemp()
                    try:
                        with zipfile.ZipFile(package_path, "r") as zip_ref:
                            zip_ref.extractall(collision_dir)

                        model_dirs = [
                            path
                            for path in Path(collision_dir).rglob("model")
                            if path.is_dir() and path.parent.name == "aotinductor"
                        ]
                        self.assertEqual(len(model_dirs), 1)
                        model_dirs[0].rename(model_dirs[0].with_name("model2"))
                        with self.assertRaises(RuntimeError):
                            load_package(collision_dir, model_name="model")
                    finally:
                        shutil.rmtree(collision_dir)

                    # Windows cannot move a loaded DLL.
                    del loaded
                    gc.collect()

                    # Verify robustness: move data deeper
                    nested_dir = os.path.join(temp_dir, "nested_dir")
                    os.makedirs(nested_dir)
                    # Move all contents to nested_dir
                    for item in os.listdir(temp_dir):
                        if item != "nested_dir":
                            shutil.move(os.path.join(temp_dir, item), nested_dir)

                    # Load from root temp_dir again, it should find it in nested_dir
                    loaded_nested = torch._inductor.aoti_load_package(temp_dir)
                    actual_nested = loaded_nested(*example_inputs)
                    self.assertEqual(actual_nested, expected)

                    # Determine if destructor deletes the files
                    del loaded_nested
                    gc.collect()

                    # In shared mode, the directory should NOT be deleted
                    # We check if we can still find some files.
                    self.assertTrue(os.path.exists(nested_dir))
                    self.assertTrue(len(os.listdir(nested_dir)) > 0)

                finally:
                    shutil.rmtree(temp_dir)

    def test_linear(self):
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
        self.check_model(Model(), example_inputs)

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    @requires_triton_ptxas_compat
    def test_compile_after_package(self):
        self.check_package_cpp_only()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        with torch.no_grad():
            example_inputs = (
                torch.randn(10, 10, device=self.device),
                torch.randn(10, 10, device=self.device),
            )
            model = Model().to(device=self.device)
            expected = model(*example_inputs)

            options = {
                "aot_inductor.package_cpp_only": self.package_cpp_only,
                # Require kernels to be compiled into .o files
                "aot_inductor.embed_kernel_binary": True,
            }
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                build_path, tmp_path = self.cmake_compile(
                    model, example_inputs, options, tmp_dir
                )

                if self.device == GPU_TYPE:
                    kernel_bin = get_kernel_bin_format(self.device)
                    self.assertTrue(not list(tmp_path.glob(f"*.{kernel_bin}")))
                    # Check that cubin binaries are embedded as object files.
                    # Either individual per-kernel .o files or a single combined .o.
                    individual_objs = list(tmp_path.glob(f"triton_*.{kernel_bin}.o"))
                    combined_obj = list(tmp_path.glob("cubins_combined.o"))
                    self.assertTrue(individual_objs or combined_obj)

                # Check if the .so file was build successfully
                so_path = build_path / "libaoti_model.so"
                self.assertTrue(so_path.exists())
                optimized = torch._export.aot_load(str(so_path), self.device)
                actual = optimized(*example_inputs)
                self.assertTrue(torch.allclose(actual, expected))

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @skipif(
        lambda device, package_cpp_only: device != GPU_TYPE,
        f"Only meant to test {GPU_TYPE}",
    )
    @requires_triton_ptxas_compat
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    def test_compile_after_package_multi_arch(self):
        if self.device != GPU_TYPE:
            raise unittest.SkipTest(f"Only meant to test {GPU_TYPE}")
        self.check_package_cpp_only()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        with torch.no_grad():
            example_inputs = (
                torch.randn(10, 10, device=self.device),
                torch.randn(10, 10, device=self.device),
            )
            model = Model().to(device=self.device)
            expected = model(*example_inputs)

            options = {
                "aot_inductor.package_cpp_only": self.package_cpp_only,
                # Expect kernel to be embedded in the final binary.
                # We will make it the default behavior for the standalone mode.
                "aot_inductor.emit_multi_arch_kernel": True,
                "aot_inductor.embed_kernel_binary": True,
            }
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                build_path, _ = self.cmake_compile(
                    model, example_inputs, options, tmp_dir
                )
                # Check if the .so file was build successfully
                so_path = build_path / "libaoti_model.so"
                self.assertTrue(so_path.exists())
                optimized = torch._export.aot_load(str(so_path), self.device)
                actual = optimized(*example_inputs)
                self.assertTrue(torch.allclose(actual, expected))

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    @requires_triton_ptxas_compat
    @torch._inductor.config.patch("test_configs.use_libtorch", True)
    def test_compile_after_package_static(self):
        # compile_standalone will set package_cpp_only=True
        self.check_package_cpp_only()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)

            def forward(self, x, y):
                return x + self.linear(y)

        with torch.no_grad():
            example_inputs = (
                torch.randn(10, 10, device=self.device),
                torch.randn(10, 10, device=self.device),
            )
            model = Model().to(device=self.device)

            # Test compilation when no name is passed in
            options = {
                "aot_inductor_mode.compile_standalone": True,
            }
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                build_path, _ = self.cmake_compile(
                    model, example_inputs, options, tmp_dir
                )
                # Check if the .a file was build successfully
                a_path = build_path / "libaoti_model.a"
                self.assertTrue(a_path.exists())

            # Test compilation when model name is passed in
            options = {
                "aot_inductor_mode.compile_standalone": True,
                "aot_inductor.model_name_for_generated_files": "linear",
            }
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                build_path, _ = self.cmake_compile(
                    model, example_inputs, options, tmp_dir
                )
                # Check if the .a file was build successfully
                a_path = build_path / "liblinear.a"
                self.assertTrue(a_path.exists())

            # test invalid model name
            options = {
                "aot_inductor_mode.compile_standalone": True,
                "aot_inductor.model_name_for_generated_files": "linear/linear",
            }
            with self.assertRaisesRegex(Exception, "Invalid AOTI model name"):
                self.cmake_compile(model, example_inputs, options, "")

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    @requires_triton_ptxas_compat
    @torch._inductor.config.patch("test_configs.use_libtorch", True)
    def test_compile_standalone_cos(self):
        # compile_standalone will set package_cpp_only=True
        self.check_package_cpp_only()

        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.cos(x)

        with torch.no_grad():
            example_inputs = (torch.randn(8, 32, device=self.device),)
            model = Model().to(device=self.device)

            # Test compilation when model name is passed in
            options = {
                "aot_inductor_mode.compile_standalone": True,
                "aot_inductor.model_name_for_generated_files": "cos",
            }
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                build_path, _ = self.cmake_compile(
                    model, example_inputs, options, tmp_dir
                )
                # Check if the .a file was build successfully
                a_path = build_path / "libcos.a"
                self.assertTrue(a_path.exists())

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    @requires_triton_ptxas_compat
    @torch._inductor.config.patch("test_configs.use_libtorch", True)
    def test_compile_with_exporter(self):
        self.check_package_cpp_only()

        class Model1(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        class Model2(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        def default(*args, **kwargs):
            return None

        example_inputs = (
            torch.ones(3, 3).to(self.device),
            torch.ones(3, 3).to(self.device),
        )

        package = _ExportPackage()
        m1 = Model1()
        m2 = Model2()
        exporter1 = package._exporter("Plus", m1)._define_overload("default", default)
        exporter2 = package._exporter("Minus", m2)._define_overload("default", default)
        exporter1(*example_inputs)
        exporter2(*example_inputs)

        for package_example_inputs in [True, False]:
            with (
                tempfile.TemporaryDirectory() as tmp_dir,
            ):
                package._compiled_and_package(
                    tmp_dir + "/package.pt2", True, package_example_inputs
                )

                # Test compiling generated files
                result = self.cmake_compile_and_run(tmp_dir)
                if package_example_inputs:
                    out_str = result.stdout
                    device_str = self.device.upper()

                    expected_result = (
                        f"output_tensor1\n 2  2  2\n 2  2  2\n 2  2  2\n[ {device_str}FloatType{{3,3}} ]\n"
                        f"output_tensor2\n 0  0  0\n 0  0  0\n 0  0  0\n[ {device_str}FloatType{{3,3}} ]\n"
                    )
                    self.assertTrue(expected_result in out_str)

    @skipif(
        lambda device, package_cpp_only: not package_cpp_only,
        "Only meant to test cpp package",
    )
    @requires_triton_ptxas_compat
    @unittest.skipIf(IS_FBCODE, "cmake won't work in fbcode")
    @torch._inductor.config.patch("test_configs.use_libtorch", True)
    def test_compile_with_exporter_weights(self):
        self.check_package_cpp_only()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(3, 3)

            def forward(self, x):
                x = self.fc1(x)
                return x

        def default(*args, **kwargs):
            return None

        example_inputs = (torch.ones(3, 3).to(self.device),)

        package = _ExportPackage()
        m1 = Model().to(self.device)
        exporter1 = package._exporter("Model", m1)._define_overload("default", default)
        exporter1(*example_inputs)
        expected_res = m1(*example_inputs)

        package_example_inputs = True
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
        ):
            package._compiled_and_package(
                tmp_dir + "/package.pt2", True, package_example_inputs
            )

            # Test compiling generated files
            self.cmake_compile_and_run(tmp_dir)
            true_res = torch.load(tmp_dir + "/output_tensor1.pt", weights_only=True)
            self.assertEqual(expected_res, true_res)

    def test_metadata(self):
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
        metadata = {"dummy": "moo"}

        with torch.no_grad():
            torch.manual_seed(0)
            model = Model().to(device=self.device)
            ref_model = copy.deepcopy(model)
            ref_inputs = copy.deepcopy(example_inputs)
            expected = ref_model(*ref_inputs)

            inductor_configs = {
                "aot_inductor.package_cpp_only": self.package_cpp_only,
                "aot_inductor.metadata": metadata,
            }

            with WritableTempFile(suffix=".pt2") as f:
                ep = torch.export.export(model, example_inputs, strict=False)
                package_path = torch._inductor.aoti_compile_and_package(
                    ep, package_path=f.name, inductor_configs=inductor_configs
                )  # type: ignore[arg-type]

                # We can load the metadata w/o loading the actual package
                loaded_metadata = (
                    torch._C._aoti.AOTIModelPackageLoader.load_metadata_from_package(
                        package_path, "model"
                    )
                )
                self.assertEqual(loaded_metadata.get("dummy"), "moo")

                with tempfile.TemporaryDirectory() as temp_dir:
                    with zipfile.ZipFile(package_path, "r") as zip_ref:
                        zip_ref.extractall(temp_dir)

                    loaded_metadata_from_directory = torch._C._aoti.AOTIModelPackageLoader.load_metadata_from_package(
                        temp_dir, "model"
                    )
                    self.assertEqual(loaded_metadata_from_directory, loaded_metadata)

                    nested_dir = os.path.join(temp_dir, "nested_dir")
                    os.makedirs(nested_dir)
                    for item in os.listdir(temp_dir):
                        if item != "nested_dir":
                            shutil.move(os.path.join(temp_dir, item), nested_dir)

                    loaded_metadata_from_nested_directory = torch._C._aoti.AOTIModelPackageLoader.load_metadata_from_package(
                        temp_dir, "model"
                    )
                    self.assertEqual(
                        loaded_metadata_from_nested_directory, loaded_metadata
                    )

                device = loaded_metadata["AOTI_DEVICE_KEY"]
                current_device_info = torch._inductor.codecache.get_device_information(
                    device
                )

                for k, v in current_device_info.items():
                    self.assertTrue(k in loaded_metadata)
                    self.assertEqual(v, loaded_metadata[k])

                compiled_model = torch._inductor.aoti_load_package(package_path)

            actual = compiled_model(*example_inputs)
            self.assertEqual(actual, expected)

        loaded_metadata = compiled_model.get_metadata()  # type: ignore[attr-defined]
        self.assertEqual(loaded_metadata.get("dummy"), "moo")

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

    def test_multiple_methods(self):
        options = {
            "aot_inductor.package": True,
            "aot_inductor.package_cpp_only": self.package_cpp_only,
        }

        class Model1(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        dim0_a = Dim("dim0_a", min=1, max=10)
        dim0_b = Dim("dim0_b", min=1, max=20)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_b}}
        example_inputs1 = (
            torch.randn(2, 4, device=self.device),
            torch.randn(3, 4, device=self.device),
        )
        ep1 = torch.export.export(
            Model1(), example_inputs1, dynamic_shapes=dynamic_shapes, strict=True
        )
        aoti_files1 = torch._inductor.aot_compile(
            ep1.module(), example_inputs1, options=options
        )

        class Model2(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.device = device

            def forward(self, x):
                t = torch.tensor(x.size(-1), device=self.device, dtype=torch.float)
                t = torch.sqrt(t * 3)
                return x * t

        example_inputs2 = (torch.randn(5, 5, device=self.device),)
        ep2 = torch.export.export(Model2(self.device), example_inputs2, strict=True)
        aoti_files2 = torch._inductor.aot_compile(
            ep2.module(), example_inputs2, options=options
        )

        with WritableTempFile(suffix=".pt2") as f:
            package_path = package_aoti(
                f.name, {"model1": aoti_files1, "model2": aoti_files2}
            )
            loaded1 = load_package(package_path, "model1")
            loaded2 = load_package(package_path, "model2")

        self.assertEqual(loaded1(*example_inputs1), ep1.module()(*example_inputs1))
        self.assertEqual(loaded2(*example_inputs2), ep2.module()(*example_inputs2))

    @unittest.skipIf(not HAS_GPU, "requires gpu")
    def test_duplicate_calls(self):
        options = {
            "aot_inductor.package": True,
        }

        device = GPU_TYPE

        class Model1(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        dim0_a = Dim("dim0_a", min=1, max=10)
        dim0_b = Dim("dim0_b", min=1, max=20)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_b}}
        example_inputs1 = (
            torch.randn(2, 4, device=device),
            torch.randn(3, 4, device=device),
        )
        self.check_model(Model1(), example_inputs1)
        ep1 = torch.export.export(
            Model1(), example_inputs1, dynamic_shapes=dynamic_shapes, strict=True
        )
        aoti_files1 = torch._inductor.aot_compile(
            ep1.module(), example_inputs1, options=options
        )

        device = "cpu"
        example_inputs2 = (
            torch.randn(2, 4, device=device),
            torch.randn(3, 4, device=device),
        )
        ep2 = torch.export.export(
            Model1(), example_inputs2, dynamic_shapes=dynamic_shapes, strict=True
        )
        aoti_files2 = torch._inductor.aot_compile(
            ep2.module(), example_inputs2, options=options
        )

        with WritableTempFile(suffix=".pt2") as f:
            package_path = package_aoti(
                f.name, {"model1": aoti_files1, "model2": aoti_files2}
            )
            loaded1 = load_package(package_path, "model1")
            loaded2 = load_package(package_path, "model2")

        self.assertTrue(
            torch.allclose(loaded1(*example_inputs1), ep1.module()(*example_inputs1))
        )
        self.assertTrue(
            torch.allclose(loaded2(*example_inputs2), ep2.module()(*example_inputs2))
        )

    def test_specified_output_dir(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        example_inputs = (
            torch.randn(2, 4, device=self.device),
            torch.randn(3, 4, device=self.device),
        )
        ep = torch.export.export(Model(), example_inputs, strict=True)
        aoti_files = torch._inductor.aot_compile(
            ep.module(),
            example_inputs,
            options={
                "aot_inductor.output_path": "tmp_output_",
                "aot_inductor.package": True,
                "aot_inductor.package_cpp_only": self.package_cpp_only,
            },
        )
        with WritableTempFile(suffix=".pt2") as f:
            package_path = package_aoti(f.name, {"model1": aoti_files})
            loaded = load_package(package_path, "model1")
        self.assertTrue(
            torch.allclose(loaded(*example_inputs), ep.module()(*example_inputs))
        )

    def test_save_buffer(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        example_inputs = (
            torch.randn(2, 4, device=self.device),
            torch.randn(3, 4, device=self.device),
        )
        ep = torch.export.export(Model(), example_inputs, strict=True)

        buffer = io.BytesIO()
        buffer = torch._inductor.aoti_compile_and_package(ep, package_path=buffer)  # type: ignore[arg-type]
        for _ in range(2):
            loaded = load_package(buffer)
            self.assertTrue(
                torch.allclose(loaded(*example_inputs), ep.module()(*example_inputs))
            )

    @skipif(
        lambda device, package_cpp_only: device != "cpu" or package_cpp_only,
        "CPU non-cpp package regression test",
    )
    def test_buffer_mutations_persist_across_package_calls(self):
        class Model(torch.nn.Module):
            def __init__(self, device):
                super().__init__()
                self.register_buffer("assign_one", torch.ones(1, device=device))
                self.register_buffer("add_one", torch.ones(1, device=device))
                self.register_buffer("slice_one", torch.ones(1, device=device))
                self.register_buffer("add_two", torch.ones(2, device=device))
                self.register_buffer("index_two", torch.ones(2, device=device))

            def forward(self):
                self.assign_one = self.assign_one + 1.0
                self.add_one.add_(1.0)
                self.slice_one[:] = self.slice_one[:] + 1.0
                self.add_two.add_(1.0)
                self.index_two[0] = self.index_two[0] + 1.0
                return (
                    self.assign_one,
                    self.add_one,
                    self.slice_one,
                    self.add_two,
                    self.index_two,
                )

        for always_keep_tensor_constants in (True, False):
            model = Model(self.device)
            ep = torch.export.export(model, tuple())
            inductor_configs = {
                "always_keep_tensor_constants": always_keep_tensor_constants,
                "aot_inductor.package_cpp_only": self.package_cpp_only,
            }
            with WritableTempFile(suffix=".pt2") as f:
                package_path = torch._inductor.aoti_compile_and_package(
                    ep,
                    package_path=f.name,
                    inductor_configs=inductor_configs,
                )
                loaded = load_package(package_path)

            actual = [tuple(out.clone() for out in loaded()) for _ in range(3)]
            expected = []
            for call_idx in range(3):
                expected_one = torch.full((1,), call_idx + 2.0, device=self.device)
                expected_two = torch.full((2,), call_idx + 2.0, device=self.device)
                expected_index = torch.tensor([call_idx + 2.0, 1.0], device=self.device)
                expected.append(
                    (
                        expected_one,
                        expected_one,
                        expected_one,
                        expected_two,
                        expected_index,
                    )
                )
            self.assertEqual(actual, expected)

    @skipif(
        lambda device, package_cpp_only: package_cpp_only,
        "No support for cpp only",
    )
    def test_package_without_weight(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.linear = torch.nn.Linear(k, n, device=device)

            def forward(self, a):
                return self.linear(a)

        M, N, K = 128, 2048, 4096
        model = Model(N, K, self.device)
        example_inputs = (torch.randn(M, K, device=self.device),)

        inductor_configs = {
            "always_keep_tensor_constants": True,
            "aot_inductor.package_constants_in_so": False,
        }
        compiled = compile(model, example_inputs, inductor_configs=inductor_configs)

        self.assertEqual(
            set(compiled.get_constant_fqns()), set(model.state_dict().keys())
        )

        compiled.load_constants(model.state_dict(), check_full_update=True)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = compiled(test_inputs)
        self.assertEqual(expected, output)

    @skipif(
        lambda device, package_cpp_only: package_cpp_only,
        "No support for cpp only",
    )
    def test_package_user_managed_weight(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.linear = torch.nn.Linear(k, n, device=device)

            def forward(self, a):
                return self.linear(a)

        M, N, K = 128, 4096, 4096
        model = Model(N, K, self.device)
        example_inputs = (torch.randn(M, K, device=self.device),)

        inductor_configs = {
            "always_keep_tensor_constants": True,
            "aot_inductor.package_constants_in_so": False,
        }
        compiled = compile(model, example_inputs, inductor_configs=inductor_configs)

        self.assertEqual(
            set(compiled.get_constant_fqns()), set(model.state_dict().keys())
        )

        compiled.load_constants(
            model.state_dict(), check_full_update=True, user_managed=False
        )

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = compiled(test_inputs)
        self.assertEqual(expected, output)

        # Let's try to modify the weight in-place, result shouldn't change.
        model.linear.weight.data *= 3.7
        new_output = compiled(test_inputs)
        self.assertEqual(new_output, output)

        # Recreate a new model that we will test against user_managed=True
        new_compiled = compile(model, example_inputs, inductor_configs=inductor_configs)
        new_compiled.load_constants(
            model.state_dict(), check_full_update=True, user_managed=True
        )

        expected = model(test_inputs)
        new_output = new_compiled(test_inputs)
        self.assertEqual(expected, new_output)

        # Try to modify the weight in-place, result should change.
        model.linear.weight.data *= 3.7
        expected = model(test_inputs)
        new_output = new_compiled(test_inputs)
        self.assertEqual(new_output, expected)

    def test_deepcopy_compiled_model(self):
        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        example_inputs = (
            torch.randn(10, 10, device=self.device),
            torch.randn(10, 10, device=self.device),
        )

        model = Model()

        compiled = compile(model, example_inputs)

        copmiled_copy = copy.deepcopy(compiled)

        expected = model(*example_inputs)
        output = compiled(*example_inputs)
        output_copy = copmiled_copy(*example_inputs)
        self.assertEqual(expected, output)
        self.assertEqual(expected, output_copy)

    @skipif(
        lambda device, package_cpp_only: package_cpp_only,
        "No support for cpp only",
    )
    def test_update_weights(self):
        class Model(torch.nn.Module):
            def __init__(self, n, k, device):
                super().__init__()
                self.linear = torch.nn.Linear(k, n, device=device)

            def forward(self, a):
                return self.linear(a)

        M, N, K = 128, 2048, 4096
        model = Model(N, K, self.device)
        example_inputs = (torch.randn(M, K, device=self.device),)

        compiled = self.check_model(model, example_inputs)

        new_state_dict = {
            "linear.weight": torch.randn(N, K, device=self.device),
            "linear.bias": torch.randn(N, device=self.device),
        }
        model.load_state_dict(new_state_dict)

        compiled.load_constants(model.state_dict(), check_full_update=True)

        test_inputs = torch.randn(M, K, device=self.device)
        expected = model(test_inputs)
        output = compiled(test_inputs)
        self.assertEqual(expected, output)

    @skipif(
        lambda device, package_cpp_only: package_cpp_only,
        "No support for cpp only",
    )
    def test_package_shared_weights(self):
        options = {
            "aot_inductor.package": True,
            "aot_inductor.package_cpp_only": self.package_cpp_only,
            "always_keep_tensor_constants": True,
            "aot_inductor.package_constants_in_so": False,
            "aot_inductor.package_constants_on_disk_format": "pickle_weights",
        }

        class Bar(torch.nn.Module):
            def __init__(self, p1, p2):
                super().__init__()
                self.p1 = p1
                self.register_buffer("p2", p2)

            def forward(self):
                self.p1 += 1
                self.p2 += 1
                return self.p1, self.p2

        class Bar2(torch.nn.Module):
            def __init__(self, p1, p2):
                super().__init__()
                self.p1 = p1
                self.register_buffer("p2", p2[2:3])

            def forward(self):
                self.p1 += 3
                self.p2 += 3
                return self.p1, self.p2

        x = torch.randn(3, 4)
        y = torch.randn(3, 4)
        buffer = torch.nn.Buffer(x.clone())
        buffer2 = torch.nn.Buffer(y.clone())
        bar1 = Bar(buffer, buffer2)
        bar2 = Bar2(buffer, buffer2)
        ep1 = torch.export.export(bar1, ())
        ep2 = torch.export.export(bar2, ())
        aoti_files1 = torch._inductor.aot_compile(ep1.module(), (), options=options)
        aoti_files2 = torch._inductor.aot_compile(ep2.module(), (), options=options)

        with WritableTempFile(suffix=".pt2") as f:
            package_path = package_aoti(
                f.name,
                {"model1": aoti_files1, "model2": aoti_files2},
            )
            pt2_contents = load_pt2(package_path, load_weights_from_disk=True)
            loaded1 = pt2_contents.aoti_runners["model1"]
            loaded2 = pt2_contents.aoti_runners["model2"]

            # note that loading like below doesn't work, because new weights will be loaded
            # for each load_package call.
            # loaded1 = load_package(package_path, "model1")
            # loaded2 = load_package(package_path, "model2")

        result_1_p1, result_1_p2 = loaded1()
        self.assertEqual(result_1_p1, x + 1)
        self.assertEqual(result_1_p2, y + 1)

        result_2_p1, result_2_p2 = loaded2()
        # the result already incremented by 1 from the run above
        self.assertEqual(result_2_p1, x + 4)
        self.assertEqual(result_2_p2, y[2:3] + 4)

        # note that the returned result will not change though p2 changed
        self.assertEqual(result_1_p2, y + 1)

        # test shared weights but user managed
        gm1 = ep1.module()
        gm2 = ep2.module()
        load_weights_to_pt2_contents(
            pt2_contents, {"model1": gm1.state_dict(), "model2": gm2.state_dict()}
        )
        result_1_p1, result_1_p2 = loaded1()
        self.assertEqual(result_1_p1, x + 1)
        self.assertEqual(result_1_p2, y + 1)
        self.assertEqual(gm1.p1, x + 1)
        self.assertEqual(gm1.p2, y + 1)

    @skipif(
        lambda device, package_cpp_only: package_cpp_only,
        "No support for cpp only",
    )
    def test_package_weights_on_disk_nested_module(self):
        options = {
            "aot_inductor.package": True,
            "aot_inductor.package_cpp_only": self.package_cpp_only,
            "always_keep_tensor_constants": True,
            "aot_inductor.package_constants_in_so": False,
            "aot_inductor.package_constants_on_disk_format": "pickle_weights",
        }

        # linear.weight's node name is linear_weight.
        # This unit test tests that we package the right weight name
        # `liear.weight`, but not `linear_weight`
        class Bar(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, x):
                return self.linear(x)

        x = torch.randn(3, 3).to(self.device)
        bar1 = Bar().to(self.device)
        ep = torch.export.export(bar1, (x,))
        package_path = torch._inductor.aoti_compile_and_package(
            ep, inductor_configs=options
        )
        pt2_contents = load_pt2(package_path, load_weights_from_disk=True)
        loaded1 = pt2_contents.aoti_runners["model"]
        self.assertEqual(loaded1(x), bar1(x))

    @contextlib.contextmanager
    def concurrent_compile(self, compile_fn, obj, name, pause_after):
        """Runs ``compile_fn`` in another thread and pauses it right after the
        first call of ``obj.name`` for which ``pause_after(*args)`` holds; the
        ``with`` block runs while it is paused, as another compile would."""
        paused, resume = threading.Event(), threading.Event()
        orig = getattr(obj, name)
        errors = []

        def hooked(*args, **kwargs):
            out = orig(*args, **kwargs)
            if (
                threading.current_thread() is thread
                and not paused.is_set()
                and pause_after(*args)
            ):
                paused.set()
                resume.wait()
            return out

        def run():
            try:
                compile_fn()
            except BaseException as e:
                errors.append(e)

        thread = threading.Thread(target=run)
        with mock.patch.object(obj, name, hooked):
            thread.start()
            try:
                while not paused.wait(1) and thread.is_alive():
                    pass
                self.assertTrue(paused.is_set(), f"never paused: {errors}")
                yield
            finally:
                resume.set()
                thread.join()
        if errors:
            raise errors[0]

    @skipif(lambda device, package_cpp_only: package_cpp_only, "builds no library")
    def test_concurrent_compile_keeps_published_library(self):
        # Compiles of one model publish the same library path, and the first
        # packages its files after releasing the compile lock. A second compile
        # links the library, then appends its mmap'd weights: the first must not
        # package the library in between.
        model = torch.nn.Linear(16, 8).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        ep = torch.export.export(model, (x,))
        options = {
            "aot_inductor.package": True,
            "aot_inductor.force_mmap_weights": True,
        }
        files = torch._inductor.aot_compile(ep.module(), (x,), options=options)

        with (
            self.concurrent_compile(
                lambda: torch._inductor.aot_compile(ep.module(), (x,), options=options),
                CppBuilder,
                "build",
                lambda builder: builder.get_target_file_path().endswith(".so"),
            ),
            WritableTempFile(suffix=".pt2") as f,
        ):
            compiled = load_package(package_aoti(f.name, files))
            with torch.no_grad():
                self.assertEqual(compiled(x), model(x))

    @skipif(lambda device, package_cpp_only: package_cpp_only, "does not load")
    def test_concurrent_compile_keeps_default_package(self):
        # Without a package_path the package goes to a path in Inductor's cache,
        # which a second compile of the same model writes too.
        model = torch.nn.Linear(16, 8).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        ep = torch.export.export(model, (x,))
        path = torch._inductor.aoti_compile_and_package(ep)

        with self.concurrent_compile(
            lambda: torch._inductor.aoti_compile_and_package(ep),
            PT2ArchiveWriter,
            "__init__",
            lambda writer, archive: str(archive).endswith(".pt2"),
        ):
            compiled = load_package(path)
            with torch.no_grad():
                self.assertEqual(compiled(x), model(x))
        # The archive is named after the package's own file name.
        with zipfile.ZipFile(path) as z:
            self.assertEqual({n.split("/")[0] for n in z.namelist()}, {Path(path).stem})

    @skipif(lambda device, package_cpp_only: package_cpp_only, "does not load")
    def test_concurrent_compile_keeps_published_metadata(self):
        # A second compile of the same model rewrites the metadata JSON files the
        # first compile packages after releasing the compile lock.
        model = torch.nn.Linear(16, 8).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        ep = torch.export.export(model, (x,))
        options = {"aot_inductor.package": True}
        files = torch._inductor.aot_compile(ep.module(), (x,), options=options)

        with (
            self.concurrent_compile(
                lambda: torch._inductor.aot_compile(ep.module(), (x,), options=options),
                json,
                "dumps",
                lambda obj, *args: isinstance(obj, dict) and "AOTI_DEVICE_KEY" in obj,
            ),
            WritableTempFile(suffix=".pt2") as f,
        ):
            path = package_aoti(f.name, files)
            with zipfile.ZipFile(path) as z:
                metadata = [
                    json.loads(z.read(n))
                    for n in z.namelist()
                    if n.endswith("_metadata.json")
                ]
            self.assertTrue(metadata)
            for m in metadata:
                self.assertEqual(m["AOTI_DEVICE_KEY"], self.device)
            compiled = load_package(path)
            with torch.no_grad():
                self.assertEqual(compiled(x), model(x))

    def test_recompile_keeps_generated_sources(self):
        # Compiling a model again must publish the same generated C++ sources,
        # with its build commands recorded once.
        model = torch.nn.Linear(16, 8).to(self.device)
        x = torch.randn(4, 16, device=self.device)
        ep = torch.export.export(model, (x,))
        configs = {"aot_inductor.package_cpp_only": self.package_cpp_only}

        def packaged_sources():
            with WritableTempFile(suffix=".pt2") as f:
                torch._inductor.aoti_compile_and_package(
                    ep, package_path=f.name, inductor_configs=configs
                )
                with zipfile.ZipFile(f.name) as z:
                    # Drop the archive root, which is named after the package file.
                    return {
                        n.split("/", 1)[1]: z.read(n)
                        for n in z.namelist()
                        if n.endswith(".cpp")
                    }

        first = packaged_sources()
        self.assertTrue(first)
        self.assertEqual(packaged_sources(), first)

    def test_loading_wrong_model(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        example_inputs = (torch.randn(10, 10, device=self.device),)
        model = Model()
        ep = torch.export.export(model, example_inputs)
        package_path = torch._inductor.aoti_compile_and_package(ep)

        with self.assertRaisesRegex(
            RuntimeError,
            "Failed to find a generated cpp file or so file for model 'forward' in the zip archive.",
        ):
            load_package(package_path, model_name="forward")


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU or sys.platform == "darwin":
        run_tests(needs="filelock")
