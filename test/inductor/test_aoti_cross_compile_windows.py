# Owner(s): ["module: inductor"]
import os
import platform
import shutil
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import torch
import torch._inductor.config
from torch._environment import is_fbcode
from torch._inductor.cpp_builder import _ensure_mingw_cudart_import_lib
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.inductor_utils import HAS_TRITON, requires_triton


@dataclass
class ModelTestConfig:
    """Configuration for a model test case."""

    name: str
    model_class: type
    example_inputs: tuple[torch.Tensor, ...]
    dynamic_shapes: dict[str, Any] | None = None
    inductor_configs: dict[str, Any] | None = None
    rtol: float = 1e-4
    atol: float = 1e-4


class WindowsCrossCompilationTestFramework:
    """
    Framework for testing cross-compilation from Linux to Windows.

    Provides reusable logic for calling compile and load test methods.
    """

    _base_path: Path | None = None
    _win_torch_libs_path: str | None = None

    @classmethod
    def base_path(cls) -> Path:
        """Get or create the base path for package files."""
        if cls._base_path is None:
            cls._base_path = Path(tempfile.mkdtemp(prefix="aoti_cross_compile_"))
        return cls._base_path

    @classmethod
    def set_base_path(cls, path: Path | str | None = None) -> None:
        """Set the base path for package files."""
        cls._base_path = Path(path) if path else None

    @classmethod
    def set_win_torch_libs_path(cls, path: str | None = None) -> None:
        """Set the path for Windows torch libs."""
        cls._win_torch_libs_path = path

    @classmethod
    def get_package_path(cls, model_name: str) -> str:
        """Get the path for a model's .pt2 package file."""
        package_dir = cls.base_path()
        package_dir.mkdir(parents=True, exist_ok=True)
        return str(package_dir / f"{model_name}_windows.pt2")

    @classmethod
    def get_win_torch_libs_path(cls) -> str:
        """Get the path for Windows torch libs."""
        if cls._win_torch_libs_path is None:
            raise RuntimeError("Windows torch libs path not set")
        return str(cls._win_torch_libs_path)

    @classmethod
    def call_compile_test(cls, obj: TestCase, device: str, config: ModelTestConfig):
        """Call a compile test method for a model configuration."""

        if "cuda" in device:
            obj.assertTrue("WINDOWS_CUDA_HOME" in os.environ)

        with torch.no_grad():
            # Windows cross-compilation is only used for GPU.
            # AOTI for CPU should be able to work as native compilation on Windows.
            model = config.model_class().to(device=device)
            example_inputs = config.example_inputs

            # Inputs should already be on gpu but ensure they are
            example_inputs = tuple(inp.to(device) for inp in example_inputs)

            # Export the model
            exported = torch.export.export(
                model, example_inputs, dynamic_shapes=config.dynamic_shapes
            )

            # Prepare inductor configs
            inductor_configs = {
                "aot_inductor.cross_target_platform": "windows",
                "aot_inductor.precompile_headers": False,
                "aot_inductor.package_constants_on_disk_format": "binary_blob",
                "aot_inductor.package_constants_in_so": False,
                "aot_inductor.aoti_shim_library_path": cls.get_win_torch_libs_path(),
            }
            if config.inductor_configs:
                inductor_configs.update(config.inductor_configs)

            # Compile and package directly to the expected location
            package_path = cls.get_package_path(config.name)
            torch._inductor.aoti_compile_and_package(
                exported,
                package_path=package_path,
                inductor_configs=inductor_configs,
            )

            obj.assertTrue(
                os.path.exists(package_path),
                lambda msg: f"{msg}\nPackage file should exist at {package_path}",
            )

    @classmethod
    def call_load_test(cls, device: str, config: ModelTestConfig):
        """Call a load test method for a model configuration."""

        package_path = cls.get_package_path(config.name)
        if not os.path.exists(package_path):
            raise unittest.SkipTest(
                f"Package file not found at {package_path}. "
                f"Run test_{config.name}_compile first."
            )

        with torch.no_grad():
            # Windows cross-compilation is only used for GPU.
            # AOTI for CPU should be able to work as native compilation on Windows.

            # Create original model for comparison
            original_model = config.model_class().to(device=device)
            example_inputs = config.example_inputs

            # Inputs should already be on gpu but ensure they are
            example_inputs = tuple(inp.to(device) for inp in example_inputs)

            # Load the compiled package
            loaded_model = torch._inductor.aoti_load_package(package_path)

            # Test with the same inputs
            original_output = original_model(*example_inputs)
            loaded_output = loaded_model(*example_inputs)

            # Compare outputs
            torch.testing.assert_close(
                original_output, loaded_output, rtol=config.rtol, atol=config.atol
            )


@unittest.skipIf(is_fbcode(), "requires x86_64-w64-mingw32-gcc")
@requires_triton()
class TestAOTInductorWindowsCrossCompilation(TestCase):
    """
    Test class for AOT Inductor Windows cross-compilation.

    Define test methods that return ModelTestConfig, and the test object
    will call compile/load test methods.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    def _define_simple(self, device):
        """Define the Simple model and its test configuration."""

        class Simple(torch.nn.Module):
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

        return ModelTestConfig(
            name="simple",
            model_class=Simple,
            example_inputs=(torch.randn(8, 10, device=device),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=1024)}},
        )

    def _define_simple_cnn(self, device):
        """Define the SimpleCNN model and its test configuration."""

        class SimpleCNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 16, 3)
                self.relu = torch.nn.ReLU()
                self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
                self.fc = torch.nn.Linear(16, 10)

            def forward(self, x):
                x = self.conv1(x)
                x = self.relu(x)
                x = self.pool(x)
                x = x.flatten(1)
                x = self.fc(x)
                return x

        return ModelTestConfig(
            name="simple_cnn",
            model_class=SimpleCNN,
            example_inputs=(torch.randn(2, 3, 32, 32, device=device),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=16)}},
            rtol=1e-3,
            atol=1e-3,
        )

    def _define_transformer(self, device):
        """Define the SimpleTransformer model and its test configuration."""

        class SimpleTransformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Linear(128, 256)
                self.attention = torch.nn.MultiheadAttention(256, 8, batch_first=True)
                self.norm1 = torch.nn.LayerNorm(256)
                self.ffn = torch.nn.Sequential(
                    torch.nn.Linear(256, 1024),
                    torch.nn.ReLU(),
                    torch.nn.Linear(1024, 256),
                )
                self.norm2 = torch.nn.LayerNorm(256)
                self.output = torch.nn.Linear(256, 10)

            def forward(self, x):
                # x shape: (batch, seq_len, input_dim)
                x = self.embedding(x)
                attn_out, _ = self.attention(x, x, x)
                x = self.norm1(x + attn_out)
                ffn_out = self.ffn(x)
                x = self.norm2(x + ffn_out)
                x = x.mean(dim=1)  # Global average pooling
                x = self.output(x)
                return x

        return ModelTestConfig(
            name="transformer",
            model_class=SimpleTransformer,
            example_inputs=(torch.randn(4, 16, 128, device=device),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=32)}},
            rtol=1e-3,
            atol=1e-3,
        )

    @unittest.skipIf(
        platform.system() == "Windows",
        "This test should run on Linux for cross-compilation",
    )
    def test_simple_compile(self, device):
        WindowsCrossCompilationTestFramework.call_compile_test(
            self, device, self._define_simple(device)
        )

    @unittest.skipIf(
        platform.system() != "Windows",
        "This test should run on Windows",
    )
    def test_simple_load(self, device):
        WindowsCrossCompilationTestFramework.call_load_test(
            device, self._define_simple(device)
        )

    @unittest.skipIf(
        platform.system() == "Windows",
        "This test should run on Linux for cross-compilation",
    )
    def test_simple_cnn_compile(self, device):
        WindowsCrossCompilationTestFramework.call_compile_test(
            self, device, self._define_simple_cnn(device)
        )

    @unittest.skipIf(
        platform.system() != "Windows",
        "This test should run on Windows",
    )
    def test_simple_cnn_load(self, device):
        WindowsCrossCompilationTestFramework.call_load_test(
            device, self._define_simple_cnn(device)
        )

    @unittest.skipIf(
        platform.system() == "Windows",
        "This test should run on Linux for cross-compilation",
    )
    def test_transformer_compile(self, device):
        WindowsCrossCompilationTestFramework.call_compile_test(
            self, device, self._define_transformer(device)
        )

    @unittest.skipIf(
        platform.system() != "Windows",
        "This test should run on Windows",
    )
    def test_transformer_load(self, device):
        WindowsCrossCompilationTestFramework.call_load_test(
            device, self._define_transformer(device)
        )


class TestEnsureMingwCudartImportLib(TestCase):
    """Unit tests for _ensure_mingw_cudart_import_lib."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp(prefix="test_mingw_cudart_")
        self.cuda_home = os.path.join(self.tmp_dir, "cuda")
        self.lib_dir = os.path.join(self.tmp_dir, "lib")
        os.makedirs(os.path.join(self.cuda_home, "bin", "x64"), exist_ok=True)
        os.makedirs(self.lib_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def _create_fake_dll(self, version: str = "130") -> str:
        dll_path = os.path.join(self.cuda_home, "bin", "x64", f"cudart64_{version}.dll")
        Path(dll_path).touch()
        return dll_path

    def _create_fake_cudart_lib(self) -> str:
        lib_path = os.path.join(self.lib_dir, "cudart.lib")
        Path(lib_path).touch()
        return lib_path

    def test_noop_when_no_windows_cuda_home(self):
        """Should skip gracefully when WINDOWS_CUDA_HOME is not set."""
        env = os.environ.copy()
        env.pop("WINDOWS_CUDA_HOME", None)
        with patch.dict(os.environ, env, clear=True):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])
        self.assertEqual(result, [])
        self.assertFalse(os.path.exists(os.path.join(self.lib_dir, "libcudart.a")))

    def test_noop_when_libcudart_a_already_exists(self):
        """Should skip generation if libcudart.a already exists."""
        existing = os.path.join(self.lib_dir, "libcudart.a")
        Path(existing).touch()
        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])
        self.assertEqual(result, [])
        self.assertTrue(os.path.exists(existing))

    @patch("torch._inductor.cpp_builder._create_msvc_gs_stubs_lib", return_value=None)
    def test_gs_stubs_fallback_when_no_dll_found(self, mock_stubs):
        """Should attempt GS stubs fallback when no cudart64_*.dll is found."""
        self._create_fake_cudart_lib()
        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            _ensure_mingw_cudart_import_lib([self.lib_dir])
        mock_stubs.assert_called_once_with(self.lib_dir)

    @patch(
        "torch._inductor.cpp_builder._create_msvc_gs_stubs_lib",
        return_value="msvc_gs_stubs",
    )
    def test_gs_stubs_returned_when_no_dll(self, mock_stubs):
        """Should return the stubs library name when DLL is unavailable."""
        self._create_fake_cudart_lib()
        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])
        self.assertEqual(result, ["msvc_gs_stubs"])

    def test_noop_when_no_writable_dir_with_cudart_lib(self):
        """Should skip gracefully when no writable directory contains cudart.lib."""
        self._create_fake_dll()
        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])
        self.assertEqual(result, [])
        self.assertFalse(os.path.exists(os.path.join(self.lib_dir, "libcudart.a")))

    @patch("subprocess.run")
    def test_successful_generation(self, mock_run: MagicMock):
        """Should call gendef and dlltool when all conditions are met."""
        dll_path = self._create_fake_dll()
        self._create_fake_cudart_lib()

        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])

        self.assertEqual(result, [])
        self.assertEqual(mock_run.call_count, 2)

        # Verify gendef call
        gendef_call = mock_run.call_args_list[0]
        gendef_cmd = gendef_call[0][0]
        self.assertEqual(gendef_cmd[0], "gendef")
        self.assertEqual(gendef_cmd[1], "-")
        self.assertEqual(gendef_cmd[2], dll_path)

        # Verify dlltool call
        dlltool_call = mock_run.call_args_list[1]
        dlltool_cmd = dlltool_call[0][0]
        self.assertEqual(dlltool_cmd[0], "x86_64-w64-mingw32-dlltool")
        self.assertIn("-d", dlltool_cmd)
        self.assertIn("-l", dlltool_cmd)
        self.assertIn("-D", dlltool_cmd)
        self.assertIn("cudart64_130.dll", dlltool_cmd)

    @patch(
        "torch._inductor.cpp_builder._create_msvc_gs_stubs_lib",
        return_value="msvc_gs_stubs",
    )
    @patch("subprocess.run", side_effect=FileNotFoundError("gendef not found"))
    def test_gs_stubs_fallback_on_gendef_not_found(self, mock_run, mock_stubs):
        """Should fall back to GS stubs when gendef is not installed."""
        self._create_fake_dll()
        self._create_fake_cudart_lib()

        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            result = _ensure_mingw_cudart_import_lib([self.lib_dir])

        self.assertEqual(result, ["msvc_gs_stubs"])
        mock_stubs.assert_called_once()

    @patch("subprocess.run")
    def test_bin_x64_fallback_to_bin(self, mock_run: MagicMock):
        """Should fall back to bin/ when bin/x64/ does not exist."""
        shutil.rmtree(os.path.join(self.cuda_home, "bin", "x64"))
        bin_dir = os.path.join(self.cuda_home, "bin")
        dll_path = os.path.join(bin_dir, "cudart64_130.dll")
        Path(dll_path).touch()
        self._create_fake_cudart_lib()

        with patch.dict(os.environ, {"WINDOWS_CUDA_HOME": self.cuda_home}):
            _ensure_mingw_cudart_import_lib([self.lib_dir])

        self.assertEqual(mock_run.call_count, 2)
        gendef_cmd = mock_run.call_args_list[0][0][0]
        self.assertIn(dll_path, gendef_cmd)


instantiate_device_type_tests(
    TestAOTInductorWindowsCrossCompilation, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    import sys

    from torch._inductor.test_case import run_tests

    # Check for --package-dir argument and remove it before unittest sees it
    package_dir = None
    win_torch_lib_dir = None
    filtered_argv = []
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == "--package-dir":
            if i + 1 < len(sys.argv):
                package_dir = sys.argv[i + 1]
                i += 2  # Skip both --package-dir and its value
            else:
                print("Error: --package-dir requires a valid directory path")
                sys.exit(1)
        elif sys.argv[i].startswith("--package-dir="):
            package_dir = sys.argv[i].split("=", 1)[1]
            i += 1
        elif sys.argv[i] == "--win-torch-lib-dir":
            if i + 1 < len(sys.argv):
                win_torch_lib_dir = sys.argv[i + 1]
                i += 2  # Skip both --win-torch-lib-dir and its value
            else:
                print("Error: --win-torch-lib-dir requires a valid directory path")
                sys.exit(1)
        elif sys.argv[i].startswith("--win-torch-lib-dir="):
            win_torch_lib_dir = sys.argv[i].split("=", 1)[1]
            i += 1
        else:
            filtered_argv.append(sys.argv[i])
            i += 1

    # Validate and set the base path for package storage
    if package_dir:
        try:
            package_path = Path(package_dir)
            package_path.mkdir(parents=True, exist_ok=True)
            # Test write access
            test_file = package_path / ".test_write"
            test_file.touch()
            test_file.unlink()
            WindowsCrossCompilationTestFramework.set_base_path(package_path)
        except Exception:
            print("Error: --package-dir requires a valid directory path")
            sys.exit(1)

    # Set Windows torch libs path if provided (only needed for compile tests)
    if win_torch_lib_dir:
        WindowsCrossCompilationTestFramework.set_win_torch_libs_path(win_torch_lib_dir)

    # Update sys.argv to remove our custom arguments
    sys.argv = filtered_argv

    if HAS_TRITON:
        run_tests(needs="filelock")
