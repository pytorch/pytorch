import distutils.command.clean
import shutil
from pathlib import Path

from setuptools import find_packages, setup

import torch
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDAExtension,
    IS_WINDOWS,
)


ROOT_DIR = Path(__file__).parent
CSRC_DIR = ROOT_DIR / "csrc"

# Include csrc from previous versions for forward compatibility testing
PREV_CSRC_DIRS = [
    ROOT_DIR.parent / "libtorch_agn_2_9_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_10_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_11_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_12_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_13_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_14_extension" / "csrc",
    ROOT_DIR.parent / "libtorch_agn_2_15_extension" / "csrc",
]


class clean(distutils.command.clean.clean):
    def run(self):
        # Run default behavior first
        distutils.command.clean.clean.run(self)

        # Remove extension
        for path in (ROOT_DIR / "libtorch_agn_2_16").glob("**/*.so"):
            path.unlink()
        # Remove build and dist and egg-info directories
        dirs = [
            ROOT_DIR / "build",
            ROOT_DIR / "dist",
            ROOT_DIR / "libtorch_agn_2_16.egg-info",
        ]
        for path in dirs:
            if path.exists():
                shutil.rmtree(str(path), ignore_errors=True)


def get_extension():
    extra_compile_args = {
        "cxx": [
            "-DTORCH_TARGET_VERSION=0x0210000000000000",
            "-DSTABLE_LIB_NAME=libtorch_agn_2_16",
        ],
    }
    if not IS_WINDOWS:
        extra_compile_args["cxx"].append("-fdiagnostics-color=always")

    mps_available = torch.backends.mps.is_available()
    xpu_available = torch.xpu.is_available()

    sources = [
        s
        for d in [CSRC_DIR, *PREV_CSRC_DIRS]
        for s in d.glob("**/*.cpp")
        if s.name != "pyobject_interop_module.cpp"
        and (s.parent.name != "mps" or mps_available)
        and (s.parent.name != "xpu" or xpu_available)
    ]

    extension = CppExtension
    libraries = []
    # allow including <cuda_runtime.h>
    if torch.cuda.is_available():
        extra_compile_args["cxx"].append("-DLAE_USE_CUDA")
        extra_compile_args["nvcc"] = [
            "-O2",
            "-DUSE_CUDA",
            "-DTORCH_TARGET_VERSION=0x0210000000000000",
            "-DSTABLE_LIB_NAME=libtorch_agn_2_16",
        ]
        extension = CUDAExtension
        sources.extend(CSRC_DIR.glob("**/*.cu"))
        libraries.append("hipblas" if torch.version.hip else "cublas")
        for prev_dir in PREV_CSRC_DIRS:
            sources.extend(prev_dir.glob("**/*.cu"))

    if mps_available:
        extra_compile_args["cxx"].append("-DUSE_MPS")

    if xpu_available:
        extra_compile_args["cxx"].append("-DUSE_XPU")
        libraries.append("torch_xpu")

    interop_cxx = ["-DTORCH_TARGET_VERSION=0x0210000000000000"]
    if not IS_WINDOWS:
        interop_cxx.append("-fdiagnostics-color=always")

    return [
        extension(
            "libtorch_agn_2_16._C",
            sources=sorted(str(s) for s in sources),
            py_limited_api=True,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=[],
        ),
        # Interop extension (_interop): an importable abi3 module exposing the
        # 2.16 Python interop helpers, mirroring libtorch_agn_2_14_extension.
        CppExtension(
            "libtorch_agn_2_16._interop",
            sources=[str(CSRC_DIR / "pyobject_interop_module.cpp")],
            py_limited_api=True,
            extra_compile_args={"cxx": interop_cxx},
        ),
    ]


setup(
    name="libtorch_agn_2_16",
    version="0.0",
    author="PyTorch Core Team",
    description="Example of libtorch agnostic extension for PyTorch 2.16+",
    packages=find_packages(exclude=("test",)),
    package_data={"libtorch_agn_2_16": ["*.dll", "*.dylib", "*.so"]},
    install_requires=[
        "torch",
    ],
    ext_modules=get_extension(),
    cmdclass={
        "build_ext": BuildExtension.with_options(no_python_abi_suffix=True),
        "clean": clean,
    },
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
