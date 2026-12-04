# Build the QuickReduce native library that ships as
#   wheel/alu_attn/quickreduce/qr_gfx1030_<vllm-abi>.so
# The Python loader selects the .so by vLLM ABI label; the binary itself is
# self-contained (no vLLM headers). Faithful to the shipped recipe: torch
# CUDAExtension via hipcc, --offload-arch=gfx1030, C++20, -O3.
# Run inside the target vLLM venv (source activate first), then copy the
# produced .so to the quickreduce/ path above.
import os, setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.environ.get("QR_NAME", "qr_gfx1030_vllm034")
ext = CUDAExtension(
    name=NAME,
    sources=[os.path.join(HERE, "..", "alu_ar_gfx1030_v5.cu")],
    extra_compile_args={"cxx": ["-O3", "-std=c++20"],
                        "nvcc": ["-O3", "-std=c++20", "--offload-arch=gfx1030", "-fno-gpu-rdc"]},
    define_macros=[("WITH_ROCM", "1"), ("USE_ROCM", "1"),
                   ("VLLM_TARGET_DEVICE", "rocm"), ("TORCH_EXTENSION_NAME", NAME)],
)
setuptools.setup(name=NAME, ext_modules=[ext], cmdclass={"build_ext": BuildExtension})
