# SPDX-License-Identifier: GPL-3.0-or-later
import os, setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
HERE = os.path.dirname(os.path.abspath(__file__))
ext = CUDAExtension(
    name="qr_gfx1030_alu0912bisA",
    sources=[os.path.join(HERE, "alu_ar_gfx1030_v3.cu")],
    extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-std=c++20"]},
    define_macros=[("WITH_ROCM","1"),("USE_ROCM","1"),("VLLM_TARGET_DEVICE","rocm"),
                   ("TORCH_EXTENSION_NAME","qr_gfx1030_alu0912bisA")],
)
setuptools.setup(name="qr_gfx1030_alu0912bisA", ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension})
