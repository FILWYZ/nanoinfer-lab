"""Build the optional NanoInfer CUDA extension in place."""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


setup(
    name="nanoinfer-cuda",
    version="0.1.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    ext_modules=[
        CUDAExtension(
            name="nanoinfer._C",
            sources=[
                str(ROOT / "csrc" / "add_rmsnorm_op.cpp"),
                str(ROOT / "csrc" / "add_rmsnorm_kernel.cu"),
                str(ROOT / "csrc" / "rope_kv_append_op.cpp"),
                str(ROOT / "csrc" / "rope_kv_append_kernel.cu"),
                str(ROOT / "csrc" / "rmsnorm_op.cpp"),
                str(ROOT / "csrc" / "rmsnorm_kernel.cu"),
                str(ROOT / "csrc" / "swiglu_op.cpp"),
                str(ROOT / "csrc" / "swiglu_kernel.cu"),
            ],
            include_dirs=[str(ROOT / "csrc")],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
