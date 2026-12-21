from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from check_wheel_tags import check_mac_wheel_minos, check_wheel_platform_tag

import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F


if "MATRIX_GPU_ARCH_VERSION" in os.environ:
    gpu_arch_ver = os.getenv("MATRIX_GPU_ARCH_VERSION")
else:
    gpu_arch_ver = os.getenv("GPU_ARCH_VERSION")  # Use fallback if available
gpu_arch_type = os.getenv("MATRIX_GPU_ARCH_TYPE")
channel = os.getenv("MATRIX_CHANNEL")
package_type = os.getenv("MATRIX_PACKAGE_TYPE")
target_os = os.getenv("TARGET_OS", sys.platform)
BASE_DIR = Path(__file__).parent.parent.parent
PYTORCH_ROOT = BASE_DIR.parent

is_cuda_system = gpu_arch_type == "cuda"
NIGHTLY_ALLOWED_DELTA = 3

MODULES = [
    {
        "name": "torchvision",
        "repo": "https://github.com/pytorch/vision.git",
        "smoke_test": "./vision/test/smoke_test.py",
        "extension": "extension",
        "repo_name": "vision",
    },
    {
        "name": "torchaudio",
        "repo": "https://github.com/pytorch/audio.git",
        "smoke_test": "./audio/test/smoke_test/smoke_test.py --no-ffmpeg",
        "extension": "_extension",
        "repo_name": "audio",
    },
]


def get_modules_for_package(package: str) -> list:
    if package == "all":
        return MODULES
    elif package == "torch_torchvision":
        return [m for m in MODULES if m["name"] == "torchvision"]
    else:
        return []


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        output = self.fc1(x)
        return output


def load_json_from_basedir(filename: str):
    try:
        with open(BASE_DIR / filename) as fptr:
            return json.load(fptr)
    except FileNotFoundError as exc:
        raise ImportError(f"File {filename} not found error: {exc.strerror}") from exc
    except json.JSONDecodeError as exc:
        raise ImportError(f"Invalid JSON {filename}") from exc


def read_release_matrix():
    return load_json_from_basedir("release_matrix.json")


def test_numpy():
    try:
        import numpy as np

        x = np.arange(5)
        torch.tensor(x)
    except ImportError:
        print("Numpy check skipped. Numpy is not installed.")


def check_version(package: str) -> None:
    release_version = os.getenv("RELEASE_VERSION")
    # if release_version is specified, use it to validate the packages
    if release_version:
        release_matrix = read_release_matrix()
        stable_version = release_matrix["torch"]
    else:
        stable_version = os.getenv("MATRIX_STABLE_VERSION")

    # only makes sense to check nightly package where dates are known
    if channel == "nightly":
        check_nightly_binaries_date(package)
    elif stable_version is not None:
        if not torch.__version__.startswith(stable_version):
            raise RuntimeError(
                f"Torch version mismatch, expected {stable_version} for channel {channel}. But its {torch.__version__}"
            )

        if release_version and package in ["all", "torch_torchvision"]:
            for module in get_modules_for_package(package):
                imported_module = importlib.import_module(module["name"])
                module_version = imported_module.__version__
                if not module_version.startswith(release_matrix[module["name"]]):
                    raise RuntimeError(
                        f"{module['name']} version mismatch, expected: \
                            {release_matrix[module['name']]} for channel {channel}. But its {module_version}"
                    )
                else:
                    print(
                        f"{module['name']} version actual: {module_version} expected: \
                        {release_matrix[module['name']]} for channel {channel}."
                    )

    else:
        print(f"Skip version check for channel {channel} as stable version is None")


def check_nightly_binaries_date(package: str) -> None:
    from datetime import datetime

    format_dt = "%Y%m%d"

    date_t_str = re.findall("dev\\d+", torch.__version__)
    date_t_delta = datetime.now() - datetime.strptime(date_t_str[0][3:], format_dt)
    if date_t_delta.days >= NIGHTLY_ALLOWED_DELTA:
        raise RuntimeError(
            f"the binaries are from {date_t_str} and are more than {NIGHTLY_ALLOWED_DELTA} days old!"
        )

    if package in ["all", "torch_torchvision"]:
        for module in get_modules_for_package(package):
            imported_module = importlib.import_module(module["name"])
            module_version = imported_module.__version__
            date_m_str = re.findall("dev\\d+", module_version)
            date_m_delta = datetime.now() - datetime.strptime(
                date_m_str[0][3:], format_dt
            )
            print(f"Nightly date check for {module['name']} version {module_version}")
            if date_m_delta.days > NIGHTLY_ALLOWED_DELTA:
                raise RuntimeError(
                    f"Expected {module['name']} to be less then {NIGHTLY_ALLOWED_DELTA} days. But its {date_m_delta}"
                )


def test_cuda_runtime_errors_captured() -> None:
    cuda_exception_missed = True
    try:
        print("Testing test_cuda_runtime_errors_captured")
        torch._assert_async(torch.tensor(0, device="cuda"))
        torch._assert_async(torch.tensor(0 + 0j, device="cuda"))
    except RuntimeError as e:
        if re.search("CUDA", f"{e}"):
            print(f"Caught CUDA exception with success: {e}")
            cuda_exception_missed = False
        else:
            raise e
    if cuda_exception_missed:
        raise RuntimeError("Expected CUDA RuntimeError but have not received!")


def test_cuda_gds_errors_captured() -> None:
    major_version = int(torch.version.cuda.split(".")[0])
    minor_version = int(torch.version.cuda.split(".")[1])

    if target_os == "windows":
        print(f"{target_os} is not supported for GDS smoke test")
        return

    if major_version < 12 or (major_version == 12 and minor_version < 6):
        print("CUDA version is not supported for GDS smoke test")
        return

    cuda_exception_missed = True
    try:
        print("Testing test_cuda_gds_errors_captured")
        with NamedTemporaryFile() as f:
            torch.cuda.gds.GdsFile(f.name, os.O_CREAT | os.O_RDWR)
        # cuFile >= 1.17 (CUDA 13.2+) compat mode: registration succeeds
        # without nvidia-fs driver, falling back to POSIX I/O
        if major_version > 13 or (major_version == 13 and minor_version >= 2):
            print("GDS handle registered successfully via compatibility mode")
            cuda_exception_missed = False
    except RuntimeError as e:
        expected_error = "cuFileHandleRegister failed"
        if re.search(expected_error, f"{e}"):
            print(f"Caught expected CUDA exception: {e}")
            cuda_exception_missed = False
        else:
            raise e
    if cuda_exception_missed:
        raise RuntimeError(
            "Expected cuFileHandleRegister failed RuntimeError but have not received!"
        )


def find_pypi_package_version(package: str) -> str | None:
    from importlib import metadata

    dists = metadata.distributions()
    for dist in dists:
        if dist.metadata["Name"].startswith(package):
            return dist.version
    return None


def find_torch_cuda_toolkit_metadata_version() -> str | None:
    from importlib import metadata

    try:
        requirements = metadata.distribution("torch").requires or []
    except metadata.PackageNotFoundError:
        return None

    for requirement in requirements:
        package, _, marker = requirement.partition(";")
        if not package.strip().lower().startswith("cuda-toolkit"):
            continue
        # Windows wheels also list the Linux pin; this check only runs on Windows.
        if "Windows" not in marker:
            continue
        match = re.search(r"==\s*(\d+\.\d+\.\d+)", package)
        if match:
            return match.group(1)
    return None


def get_matrix_python_versions() -> set[str] | None:
    """Python versions in FULL_PYTHON_VERSIONS of generate_binary_build_matrix.py.

    The free-threaded "t" suffix is dropped since "3.14t" shares the "3.14" classifier.
    Returns None if the script is not available (e.g. wheel tested outside a checkout).
    """
    matrix_script = (
        PYTORCH_ROOT / ".github" / "scripts" / "generate_binary_build_matrix.py"
    )
    if not matrix_script.exists():
        return None
    for node in ast.parse(matrix_script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "FULL_PYTHON_VERSIONS"
            for t in node.targets
        ):
            return {v.removesuffix("t") for v in ast.literal_eval(node.value)}
    raise RuntimeError(f"FULL_PYTHON_VERSIONS not found in {matrix_script}")


def check_python_metadata() -> None:
    """Validate Requires-Python and Python version Classifiers in torch wheel METADATA.

    They must agree with each other, include the running interpreter and, when
    generate_binary_build_matrix.py is available, match its FULL_PYTHON_VERSIONS 1:1.
    """
    from importlib import metadata

    try:
        torch_metadata = metadata.metadata("torch")
    except metadata.PackageNotFoundError:
        print("torch distribution metadata not found, skipping Python metadata check")
        return

    requires_python = torch_metadata.get("Requires-Python", "")
    match = re.fullmatch(r">=\s*3\.(\d+)", requires_python.strip())
    if match is None:
        raise RuntimeError(
            f"Unexpected Requires-Python in torch wheel metadata: {requires_python!r}, "
            "expected '>=3.X'"
        )
    min_version = f"3.{match.group(1)}"

    classifier_versions = {
        c.rsplit("::", 1)[1].strip()
        for c in torch_metadata.get_all("Classifier", [])
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    }
    if not classifier_versions:
        raise RuntimeError("No Python version Classifier in torch wheel metadata")

    def sort_key(version: str) -> int:
        return int(version.split(".")[1])

    errors = []
    if min(classifier_versions, key=sort_key) != min_version:
        errors.append(
            f"Requires-Python is {requires_python!r} but the lowest Python Classifier "
            f"is {min(classifier_versions, key=sort_key)}"
        )
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    if current not in classifier_versions:
        errors.append(f"Running Python {current} has no matching Classifier")
    matrix_versions = get_matrix_python_versions()
    if matrix_versions is None:
        print("generate_binary_build_matrix.py not found, skipping build matrix check")
    elif classifier_versions != matrix_versions:
        not_in_metadata = sorted(matrix_versions - classifier_versions, key=sort_key)
        not_in_matrix = sorted(classifier_versions - matrix_versions, key=sort_key)
        errors.append(
            "Python Classifiers do not match FULL_PYTHON_VERSIONS in "
            f"generate_binary_build_matrix.py: missing from metadata {not_in_metadata}, "
            f"missing from matrix {not_in_matrix}"
        )
    if errors:
        raise RuntimeError(
            "torch wheel Python metadata check failed:\n  " + "\n  ".join(errors)
        )
    print(
        f"Python metadata check passed: Requires-Python {requires_python}, "
        f"Classifiers {sorted(classifier_versions, key=sort_key)}"
    )


def get_expected_cuda_toolkit_version_windows(cuda_version: str) -> str | None:
    bat_file = (
        PYTORCH_ROOT / ".ci" / "pytorch" / "windows" / "internal" / "cuda_install.bat"
    )
    if not bat_file.exists():
        print(f"Warning: {bat_file} not found, skipping CUDA toolkit version check")
        return None

    cuda_ver_nodot = cuda_version.replace(".", "")
    pattern = (
        rf":cuda{re.escape(cuda_ver_nodot)}\s*"
        r"[\s\S]*?set CUDA_INSTALL_EXE=cuda_(\d+\.\d+\.\d+)"
        r"(?:_[0-9.]+)?_windows\.exe"
    )
    match = re.search(pattern, bat_file.read_text())
    if match:
        return match.group(1)
    return None


# CUPTI DLL names vary between CTK patch releases. Verify that the runtime CTK
# matches the build CTK; future CTK versions fix this naming mismatch.
def check_cuda_toolkit_version(
    cuda_version: str, cuda_toolkit_metadata_version: str | None
) -> None:
    if sys.platform != "win32":
        print(
            f"CUDA toolkit patch version check not required / supported on platform {sys.platform}"
        )
        return
    expected = get_expected_cuda_toolkit_version_windows(cuda_version)
    source = "cuda_install.bat"

    if cuda_toolkit_metadata_version is None:
        raise RuntimeError(
            "Can't find cuda-toolkit requirement in torch wheel metadata "
            f"for CUDA {cuda_version}"
        )
    if expected is None:
        print(
            f"Warning: Could not determine expected CUDA toolkit version for CUDA "
            f"{cuda_version} from {source}, skipping validation"
        )
        return
    if cuda_toolkit_metadata_version != expected:
        raise RuntimeError(
            f"CUDA toolkit version mismatch for CUDA {cuda_version}. "
            f"Wheel metadata: {cuda_toolkit_metadata_version} "
            f"Expected: {expected} (from {source})"
        )
    print(
        f"CUDA toolkit version check passed: {cuda_toolkit_metadata_version} "
        f"matches expected {expected} from {source}"
    )


def get_expected_cudnn_version_linux(cuda_version: str) -> str | None:
    """Parse expected cuDNN version from generate_binary_build_matrix.py for Linux.

    Reads PYTORCH_EXTRA_INSTALL_REQUIREMENTS and extracts the cudnn version
    for the given CUDA version (e.g. "12.6").
    """
    matrix_script = (
        PYTORCH_ROOT / ".github" / "scripts" / "generate_binary_build_matrix.py"
    )
    if not matrix_script.exists():
        print(f"Warning: {matrix_script} not found, skipping cuDNN version check")
        return None

    content = matrix_script.read_text()
    # Match the full cudnn package version like nvidia-cudnn-cu12==9.10.2.21
    # and extract major.minor.patch (dropping the build number)
    pattern = (
        rf'"{re.escape(cuda_version)}":\s*\{{\s*"linux":\s*\(\s*'
        r"[\s\S]*?nvidia-cudnn-cu\d+==(\d+\.\d+\.\d+)\.\d+"
    )
    match = re.search(pattern, content)
    if match:
        return match.group(1)
    return None


def get_expected_cudnn_version_windows(cuda_version: str) -> str | None:
    """Parse expected cuDNN version from cuda_install.bat for Windows.

    Reads the batch file and extracts EXPECTED_CUDNN_VERSION for the given
    CUDA version (e.g. "12.6" maps to CUDA_VER 126).
    """
    bat_file = (
        PYTORCH_ROOT / ".ci" / "pytorch" / "windows" / "internal" / "cuda_install.bat"
    )
    if not bat_file.exists():
        print(f"Warning: {bat_file} not found, skipping cuDNN version check")
        return None

    content = bat_file.read_text()
    # Convert "12.6" to "126" to match batch file's CUDA_VER format
    cuda_ver_nodot = cuda_version.replace(".", "")
    # Match: if %CUDA_VER% EQU 126 ( ... set EXPECTED_CUDNN_VERSION=9.10.2 )
    pattern = (
        rf"if %CUDA_VER% EQU {re.escape(cuda_ver_nodot)}\s*\("
        r"[\s\S]*?set EXPECTED_CUDNN_VERSION=(\d+\.\d+\.\d+)"
    )
    match = re.search(pattern, content)
    if match:
        return match.group(1)
    return None


def check_cudnn_version(cuda_version: str, actual_cudnn_version: str) -> None:
    """Validate cuDNN version matches expected version from build config files."""
    if sys.platform in ["linux", "linux2"]:
        expected = get_expected_cudnn_version_linux(cuda_version)
        source = "generate_binary_build_matrix.py"
    elif sys.platform == "win32":
        expected = get_expected_cudnn_version_windows(cuda_version)
        source = "cuda_install.bat"
    else:
        print(f"cuDNN version check not supported on platform {sys.platform}")
        return

    if expected is None:
        print(
            f"Warning: Could not determine expected cuDNN version for CUDA {cuda_version} "
            f"from {source}, skipping validation"
        )
        return

    if not actual_cudnn_version.startswith(expected):
        raise RuntimeError(
            f"cuDNN version mismatch for CUDA {cuda_version}. "
            f"Loaded: {actual_cudnn_version} Expected: {expected} (from {source})"
        )
    print(
        f"cuDNN version check passed: {actual_cudnn_version} matches "
        f"expected {expected} from {source}"
    )


def cudnn_to_version_str(cudnn_version: int) -> str:
    patch = int(cudnn_version % 10)
    minor = int((cudnn_version / 100) % 100)
    major = int((cudnn_version / 10000) % 10000)
    return f"{major}.{minor}.{patch}"


def compare_pypi_to_torch_versions(
    package: str, pypi_version: str, torch_version: str
) -> None:
    if pypi_version is None:
        raise RuntimeError(f"Can't find {package} in PyPI for Torch: {torch_version}")
    if pypi_version.startswith(torch_version):
        print(f"Found matching {package}. Torch: {torch_version} PyPI {pypi_version}")
    else:
        raise RuntimeError(
            f"Wrong {package} version. Torch: {torch_version} PyPI: {pypi_version}"
        )


def smoke_test_cuda(
    package: str,
    runtime_error_check: str,
    torch_compile_check: str,
    pypi_pkg_check: str,
) -> None:
    if not torch.cuda.is_available() and is_cuda_system:
        raise RuntimeError(f"Expected CUDA {gpu_arch_ver}. However CUDA is not loaded.")

    if package in ["all", "torch_torchvision"] and is_cuda_system:
        for module in get_modules_for_package(package):
            imported_module = importlib.import_module(module["name"])
            # TBD for vision move extension module to private so it will
            # be _extension.
            version = "N/A"
            if module["extension"] == "extension":
                version = imported_module.extension._check_cuda_version()
            else:
                version = imported_module._extension._check_cuda_version()
            print(f"{module['name']} CUDA: {version}")

    # torch.compile is not supported on Python 3.16+ yet, so skip the compile
    # smoke test there instead of failing the wheel test.
    if (
        torch_compile_check == "enabled"
        and sys.version_info < (3, 16)
        and target_os
        in [
            "linux",
            "linux-aarch64",
            "macos-arm64",
            "darwin",
        ]
    ):
        if torch.cuda.is_available():
            compile_device = "cuda"
        elif torch.xpu.is_available():
            compile_device = "xpu"
        else:
            compile_device = "cpu"
        smoke_test_compile(compile_device)
        smoke_test_compile_dynamic_indirect_indexing()

    if torch.cuda.is_available():
        if torch.version.cuda != gpu_arch_ver:
            raise RuntimeError(
                f"Wrong CUDA version. Loaded: {torch.version.cuda} Expected: {gpu_arch_ver}"
            )

        print(f"torch cuda: {torch.version.cuda}")
        torch.cuda.init()
        print("CUDA initialized successfully")
        print(f"Number of CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")

        print(f"cuDNN enabled? {torch.backends.cudnn.enabled}")
        torch_cudnn_version = cudnn_to_version_str(torch.backends.cudnn.version())
        print(f"Torch cuDNN version: {torch_cudnn_version}")

        torch_cudnn_compile_version = torch._C._cudnn.getCompileVersion()
        print(f"Torch cuDNN compile-time version: {torch_cudnn_compile_version}")
        torch_cudnn_runtime_version = tuple(
            [int(x) for x in torch_cudnn_version.split(".")]
        )
        # Same rule as torch.backends.cudnn: same major, runtime at least as new.
        if (
            torch_cudnn_runtime_version[0] != torch_cudnn_compile_version[0]
            or torch_cudnn_runtime_version < torch_cudnn_compile_version
        ):
            raise RuntimeError(
                "cuDNN runtime version is not compatible with the compile version. "
                f"Loaded: {torch_cudnn_runtime_version} "
                f"Compiled: {torch_cudnn_compile_version}"
            )

        check_cudnn_version(gpu_arch_ver, torch_cudnn_version)

        if sys.platform in ["linux", "linux2"]:
            torch_nccl_version = ".".join(str(v) for v in torch.cuda.nccl.version())
            print(f"Torch nccl; version: {torch_nccl_version}")
            # torch.cuda.nccl.version() is the compile-time version; ask the
            # loaded libnccl for the runtime one.
            pg_nccl = torch.distributed.ProcessGroupNCCL
            build_nccl = pg_nccl.get_build_nccl_version()
            runtime_nccl = pg_nccl.get_runtime_nccl_version()
            print(f"NCCL build: {build_nccl}, runtime: {runtime_nccl}")
            if runtime_nccl[0] != build_nccl[0] or runtime_nccl < build_nccl:
                raise RuntimeError(
                    "NCCL runtime version is not compatible with the compile version. "
                    f"Loaded: {runtime_nccl} Compiled: {build_nccl}"
                )

        if (
            pypi_pkg_check == "enabled"
            and sys.platform == "win32"
            and platform.machine().lower() in ("amd64", "x86_64")
        ):
            cuda_toolkit_metadata_version = find_torch_cuda_toolkit_metadata_version()
            check_cuda_toolkit_version(gpu_arch_ver, cuda_toolkit_metadata_version)
            compare_pypi_to_torch_versions(
                "cuda-toolkit",
                find_pypi_package_version("cuda-toolkit"),
                cuda_toolkit_metadata_version,
            )
            compare_pypi_to_torch_versions(
                "cudnn", find_pypi_package_version("nvidia-cudnn"), torch_cudnn_version
            )
        if pypi_pkg_check == "enabled" and (sys.platform in ["linux", "linux2"]):
            compare_pypi_to_torch_versions(
                "cudnn", find_pypi_package_version("nvidia-cudnn"), torch_cudnn_version
            )
            compare_pypi_to_torch_versions(
                "nccl", find_pypi_package_version("nvidia-nccl"), torch_nccl_version
            )

        if runtime_error_check == "enabled":
            test_cuda_runtime_errors_captured()


def smoke_test_conv2d() -> None:
    import torch.nn as nn

    print("Testing smoke_test_conv2d")
    # With square kernels and equal stride
    m = nn.Conv2d(16, 33, 3, stride=2)
    # non-square kernels and unequal stride and with padding
    m = nn.Conv2d(16, 33, (3, 5), stride=(2, 1), padding=(4, 2))
    if m is None:
        raise AssertionError("Conv2d with non-square kernels returned None")
    # non-square kernels and unequal stride and with padding and dilation
    basic_conv = nn.Conv2d(
        16, 33, (3, 5), stride=(2, 1), padding=(4, 2), dilation=(3, 1)
    )
    input = torch.randn(20, 16, 50, 100)
    output = basic_conv(input)

    if is_cuda_system:
        print("Testing smoke_test_conv2d with cuda")
        conv = nn.Conv2d(3, 3, 3).cuda()
        x = torch.randn(1, 3, 24, 24, device="cuda")
        with torch.cuda.amp.autocast():
            out = conv(x)
        if out is None:
            raise AssertionError("Conv2d with cuda autocast returned None")

        supported_dtypes = [torch.float16, torch.float32, torch.float64]
        for dtype in supported_dtypes:
            print(f"Testing smoke_test_conv2d with cuda for {dtype}")
            conv = basic_conv.to(dtype).cuda()
            input = torch.randn(20, 16, 50, 100, device="cuda").type(dtype)
            output = conv(input)
            if output is None:
                raise AssertionError(f"Conv2d with cuda for {dtype} returned None")


def test_linalg(device="cpu") -> None:
    print(f"Testing smoke_test_linalg on {device}")
    A = torch.randn(5, 3, device=device)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    if not (
        U.shape == A.shape
        and S.shape == torch.Size([3])
        and Vh.shape == torch.Size([3, 3])
    ):
        raise AssertionError(
            f"SVD shapes mismatch: U.shape={U.shape}, S.shape={S.shape}, Vh.shape={Vh.shape}"
        )
    torch.dist(A, U @ torch.diag(S) @ Vh)

    U, S, Vh = torch.linalg.svd(A)
    if not (
        U.shape == torch.Size([5, 5])
        and S.shape == torch.Size([3])
        and Vh.shape == torch.Size([3, 3])
    ):
        raise AssertionError(
            f"SVD full_matrices shapes mismatch: U.shape={U.shape}, S.shape={S.shape}, Vh.shape={Vh.shape}"
        )
    torch.dist(A, U[:, :3] @ torch.diag(S) @ Vh)

    A = torch.randn(7, 5, 3, device=device)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    torch.dist(A, U @ torch.diag_embed(S) @ Vh)

    if device == "cuda":
        supported_dtypes = [torch.float32, torch.float64]
        for dtype in supported_dtypes:
            print(f"Testing smoke_test_linalg with cuda for {dtype}")
            A = torch.randn(20, 16, 50, 100, device=device, dtype=dtype)
            torch.linalg.svd(A)


def _inv_eps(r: float, a: float = 600.0, e_in: float = 12.25, n: int = 15):
    """Fourier (Toeplitz) matrix of 1/epsilon for a circular inclusion of radius r.

    A 961x961 Hermitian matrix with condition number 12.25.
    """
    m = torch.arange(-n, n + 1, dtype=torch.float64)
    mx, my = (v.reshape(-1) for v in torch.meshgrid(m, m, indexing="ij"))
    dx = mx[:, None] - mx[None, :]
    dy = my[:, None] - my[None, :]
    g = 2 * math.pi / a * torch.hypot(dx, dy)
    f = math.pi * r**2 / a**2
    # g == 0 gives 0/0 = nan, which torch.where discards in favor of f.
    s = torch.where(
        g == 0,
        torch.full_like(g, f),
        2 * f * torch.special.bessel_j1(g * r) / (g * r),
    )
    return ((-1.0) ** (dx + dy) * (1 / e_in - 1) * s + (g == 0)).to(torch.complex128)


def _mkl_version() -> tuple[int, int] | None:
    """(year, minor) of the MKL PyTorch is linked with, e.g. (2026, 2).

    Parsed from the line torch.__config__.show() prints under AT_MKL_ENABLED
    (aten/src/ATen/Version.cpp), which comes from mkl_get_version_string: "Intel(R)
    oneAPI Math Kernel Library Version 2026.2-Product Build ...".
    """
    match = re.search(
        r"Math Kernel Library Version (\d+)\.(\d+)", torch.__config__.show()
    )
    return (int(match[1]), int(match[2])) if match else None


def check_mkl_version() -> tuple[int, int] | None:
    """Fail if PyTorch is linked with an MKL older than 2026.2, which has the LAPACK
    DLASD2 bug (https://github.com/pytorch/pytorch/issues/202596).

    Returns the version, or None for a build without MKL (nothing to check).
    """
    if not torch.backends.mkl.is_available():
        return None
    mkl_version = _mkl_version()
    if mkl_version is None:
        # Every build with MKL prints it, so a missing line means the format changed.
        raise RuntimeError(
            "PyTorch is built with MKL but torch.__config__.show() has no MKL "
            "version line to check"
        )
    if mkl_version < (2026, 2):
        raise RuntimeError(
            f"PyTorch is linked with MKL {mkl_version[0]}.{mkl_version[1]}, which has "
            "the LAPACK DLASD2 bug (fixed in MKL 2026.2): torch.linalg.svd can fail "
            "on well-conditioned matrices"
        )
    print(f"MKL {mkl_version[0]}.{mkl_version[1]}: has the LAPACK DLASD2 fix")
    return mkl_version


def test_linalg_svd_dlasd2() -> None:
    """Regression test for https://github.com/pytorch/pytorch/issues/202596

    MKL before 2026.2 (like Reference-LAPACK before PR #1140) has a DLASD2
    deflation bug: ?gesdd with jobz='A'/'S' returns info=1 for tightly clustered
    singular values, so torch.linalg.svd raises LinAlgError on a well-conditioned
    matrix. Whether a dense matrix hits it depends on last-bit rounding, which
    changes with the ISA and the thread count; with the affected MKL, one thread
    and r=158.05 fail on an AVX-512 machine.
    """
    if not torch.backends.mkl.is_available():
        # Other builds (OpenBLAS, Accelerate) bring their own LAPACK, which is
        # not what this checks.
        print("Skipping smoke_test_linalg_svd_dlasd2: PyTorch is not built with MKL")
        return
    print("Testing smoke_test_linalg_svd_dlasd2")
    # The numeric reproducer below can pass with an affected MKL, because it
    # depends on rounding, so check the version directly as well.
    mkl_version = check_mkl_version()
    A = _inv_eps(158.05)
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        try:
            U, S, Vh = torch.linalg.svd(A)
        except torch.linalg.LinAlgError as e:
            raise RuntimeError(
                "torch.linalg.svd failed on a well-conditioned matrix with MKL "
                f"{mkl_version[0]}.{mkl_version[1]}, which should have the DLASD2 fix: "
                f"the bug is still there or has come back. {e}"
            ) from e
    finally:
        torch.set_num_threads(num_threads)
    recon_err = (A - U @ torch.diag(S).to(U.dtype) @ Vh).abs().max().item()
    if not math.isfinite(recon_err) or recon_err > 1e-9:
        raise AssertionError(f"SVD reconstruction error too large: {recon_err}")


def test_sdpa(device="cpu", dtype=torch.float16) -> None:
    """Regression test for https://github.com/pytorch/pytorch/issues/167602
    Without nvrtc_builtins on CuDNN-9.13 on CUDA-13 fails with ` No valid execution plans built.`
    """
    print(f"Testing SDPA on {device} using type {dtype}")
    k, q, v = torch.rand(3, 1, 16, 77, 64, dtype=dtype, device=device).unbind(0)
    attn = torch.rand(1, 1, 77, 77, dtype=dtype, device=device)
    rc = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn)
    if rc.isnan().any().item() is not False:
        raise AssertionError("SDPA output contains NaN values")


def smoke_test_compile(device: str = "cpu") -> None:
    supported_dtypes = [torch.float16, torch.float32, torch.float64]
    # Intel client GPUs (e.g. Arc) have no native fp64.
    if device == "xpu" and not torch.xpu.get_device_properties().has_fp64:
        supported_dtypes.remove(torch.float64)

    def foo(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x) + torch.cos(x)

    for dtype in supported_dtypes:
        print(f"Testing smoke_test_compile for {device} and {dtype}")
        x = torch.rand(3, 3, device=device).type(dtype)
        x_eager = foo(x)
        x_pt2 = torch.compile(foo)(x)
        torch.testing.assert_close(x_eager, x_pt2)

    # Check that SIMD were detected for the architecture
    if device == "cpu":
        from torch._inductor.codecache import pick_vec_isa

        isa = pick_vec_isa()
        if not isa:
            raise RuntimeError("Can't detect vectorized ISA for CPU")
        print(f"Picked CPU ISA {type(isa).__name__} bit width {isa.bit_width()}")

    # Reset torch dynamo since we are changing mode
    torch._dynamo.reset()
    dtype = torch.float32
    torch.set_float32_matmul_precision("high")
    print(f"Testing smoke_test_compile with mode 'max-autotune' for {dtype}")
    x = torch.rand(64, 1, 28, 28, device=device).type(torch.float32)
    model = Net().to(device=device)
    x_pt2 = torch.compile(model, mode="max-autotune")(x)


def smoke_test_compile_dynamic_indirect_indexing(device: str = "cuda") -> None:
    """Regression check for gh-194490: gather/scatter around a loop reduction
    emitted Triton whose epilogue read a loop-local temp. Only reproduces on the
    second compile, once a differing shape triggers automatic dynamic shapes.
    """
    # fix (gh-194786) is in 2.14. This skip should be removed if also cherry-picked
    # into prior versions.
    from torch.torch_version import TorchVersion

    if TorchVersion(torch.__version__) < (2, 14):
        print(f"Skipping dynamic indirect indexing test on torch {torch.__version__}")
        return

    if not torch.cuda.is_available():
        print("CUDA is not available, skipping dynamic indirect indexing test")
        return

    def normalize_selected(
        x: torch.Tensor, buf: torch.Tensor, idx: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = idx.unsqueeze(-1)
        selected = torch.gather(buf, -2, idx)
        stat = x.float().pow(2).mean(dim=-1, keepdim=True)
        updated = torch.where(
            (1.0 - beta).abs() >= 0.5,
            stat,
            torch.lerp(selected, stat, 1.0 - beta),
        )
        normalized = x.float() / (updated.sqrt() + 1e-8)
        return normalized, buf.scatter(-2, idx, updated)

    compiled = torch.compile(normalize_selected, fullgraph=True)

    # Second shape forces automatic dynamic; 4096 keeps the reduction non-persistent.
    for rows in (64, 32):
        k = rows // 4
        torch.manual_seed(0)
        x = torch.randn(2, k, 4096, device=device, dtype=torch.bfloat16)
        buf = torch.randn(2, rows, 1, device=device, dtype=torch.float32).abs()
        idx = torch.stack([torch.randperm(rows, device=device)[:k] for _ in range(2)])
        beta = torch.tensor(0.95, device=device)

        print(f"Testing compile with dynamic indirect indexing, rows={rows}")
        expected = normalize_selected(x, buf, idx, beta)
        actual = compiled(x, buf, idx, beta)
        torch.cuda.synchronize()
        # Loose: eager/Inductor differ by reduction order; codegen success is the check.
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


NVSHMEM_ALLOC_SCRIPT = """
import sys

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

torch.cuda.set_device(0)
dist.init_process_group(
    "nccl",
    init_method=f"file://{sys.argv[1]}",
    rank=0,
    world_size=1,
    device_id=torch.device("cuda", 0),
)
symm_mem.set_backend("NVSHMEM")
symm_mem.empty(1024, device="cuda").fill_(1)
torch.cuda.synchronize()
dist.destroy_process_group()
"""


def smoke_test_nvshmem() -> None:
    if not torch.cuda.is_available() or target_os == "windows":
        print("Windows platform or CUDA is not available, skipping NVSHMEM test")
        return

    # Check if NVSHMEM is compiled in current build
    try:
        from torch._C._distributed_c10d import _is_nvshmem_available
    except ImportError:
        # Not built with NVSHMEM support.
        # torch is not compiled with NVSHMEM prior to 2.9
        from torch.torch_version import TorchVersion

        if TorchVersion(torch.__version__) < (2, 9):
            return
        else:
            # After 2.9: NVSHMEM is expected to be compiled in current build
            raise RuntimeError("torch not compiled with NVSHMEM") from None

    print("torch compiled with NVSHMEM")

    # Check if NVSHMEM is available on current system.
    print(f"NVSHMEM available at run time: {_is_nvshmem_available()}")
    if not _is_nvshmem_available():
        return

    # The first allocation initializes NVSHMEM, which aborts the process when the
    # installed nvidia-nvshmem wheel differs from the version torch was built with
    # (https://github.com/pytorch/pytorch/issues/210265), so run it in a child.
    with TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-c", NVSHMEM_ALLOC_SCRIPT, os.path.join(tmp, "store")],
            capture_output=True,
            text=True,
            timeout=300,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"NVSHMEM allocation failed with exit code {result.returncode}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    print("NVSHMEM allocation passed")


def smoke_test_modules(package: str):
    cwd = os.getcwd()
    for module in get_modules_for_package(package):
        if module["repo"]:
            if not os.path.exists(f"{cwd}/{module['repo_name']}"):
                print(f"Path does not exist: {cwd}/{module['repo_name']}")
                try:
                    subprocess.check_output(
                        f"git clone --depth 1 {module['repo']}",
                        stderr=subprocess.STDOUT,
                        shell=True,
                    )
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(
                        f"Cloning {module['repo']} FAIL: {exc.returncode} Output: {exc.output}"
                    ) from exc
            try:
                smoke_test_command = f"python3 {module['smoke_test']}"
                if target_os == "windows":
                    smoke_test_command = f"python {module['smoke_test']}"
                output = subprocess.check_output(
                    smoke_test_command,
                    stderr=subprocess.STDOUT,
                    shell=True,
                    universal_newlines=True,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"Module {module['name']} FAIL: {exc.returncode} Output: {exc.output}"
                ) from exc
            else:
                print(f"Output: \n{output}\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mkl-version-only",
        help="Only check that the MKL PyTorch is linked with has the LAPACK DLASD2 fix",
        action="store_true",
    )
    parser.add_argument(
        "--package",
        help="Package to include in smoke testing",
        type=str,
        choices=["all", "torch_torchvision", "torchonly"],
        default="all",
    )
    parser.add_argument(
        "--runtime-error-check",
        help="No Runtime Error check",
        type=str,
        choices=["enabled", "disabled"],
        default="enabled",
    )
    parser.add_argument(
        "--torch-compile-check",
        help="Check torch compile",
        type=str,
        choices=["enabled", "disabled"],
        default="enabled",
    )
    parser.add_argument(
        "--pypi-pkg-check",
        help="Check pypi package versions cuda-toolkit, cudnn, and nccl",
        type=str,
        choices=["enabled", "disabled"],
        default="enabled",
    )
    return parser.parse_args()


def main() -> None:
    options = parse_args()
    print(f"torch: {torch.__version__}")
    if options.mkl_version_only:
        # For wheel types whose tests skip the rest of this file (Linux XPU and
        # ROCm) and for every Windows wheel, run before the no-GPU early exit in
        # smoke_test.bat.
        check_mkl_version()
        return
    print(torch.__config__.parallel_info())
    # All PyTorch binary builds should be built with OpenMP
    if not torch.backends.openmp.is_available():
        raise RuntimeError("PyTorch must be built with OpenMP support")

    check_version(options.package)
    smoke_test_conv2d()
    test_linalg()
    test_linalg_svd_dlasd2()
    test_numpy()
    test_sdpa()

    if is_cuda_system:
        test_linalg("cuda")
        test_cuda_gds_errors_captured()
        test_sdpa("cuda")

    if options.package in ["all", "torch_torchvision"]:
        smoke_test_modules(options.package)

    smoke_test_cuda(
        options.package,
        options.runtime_error_check,
        options.torch_compile_check,
        options.pypi_pkg_check,
    )

    smoke_test_nvshmem()

    check_wheel_platform_tag()
    check_mac_wheel_minos()
    check_python_metadata()


if __name__ == "__main__":
    main()
