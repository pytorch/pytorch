from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CppExtension


setup(
    name="libtorch_agn_2_17",
    version="0.0",
    packages=["libtorch_agn_2_17"],
    install_requires=["torch"],
    ext_modules=[
        CppExtension(
            "libtorch_agn_2_17._C",
            sources=["csrc/c10d.cpp"],
            py_limited_api=True,
            extra_compile_args=[
                "-DTORCH_TARGET_VERSION=0x0211000000000000",
                "-DSTABLE_LIB_NAME=libtorch_agn_2_17",
            ],
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
