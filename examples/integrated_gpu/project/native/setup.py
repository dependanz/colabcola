"""Build a genuine torch CUDA wheel during named-environment provisioning."""
import os
from pathlib import Path
import shutil
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

prefix = Path(sys.prefix).resolve()
assert Path(CUDA_HOME).resolve() == prefix
assert Path(shutil.which("nvcc")).resolve().is_relative_to(prefix)
assert os.environ.get("TORCH_CUDA_ARCH_LIST") == "7.5"

setup(
    name="colabcola-integrated-cuda",
    version="1.0.0",
    ext_modules=[CUDAExtension(
        "colabcola_integrated_cuda",
        sources=["extension.cu"],
        extra_compile_args={"cxx": ["-O0"], "nvcc": ["-O0"]},
    )],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
