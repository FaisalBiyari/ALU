# SPDX-License-Identifier: GPL-3.0-only
"""Build the Linux/ROCm engine from a source-only staging directory."""
import os
from pathlib import Path
import runpy
import sys
import sysconfig

if not sys.platform.startswith("linux"):
    raise RuntimeError("ALU Attention supports Linux only")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if any((ROOT / "wheel/alu_attn").rglob("*.so")):
    raise RuntimeError("Prebuilt libraries in source tree; use scripts/build_engine_wheel.py")

manifest = runpy.run_path(str(ROOT / "alu_build_manifest.py"))
dependencies = manifest["native_inputs"](ROOT)
identity_header = ROOT / manifest["IDENTITY_HEADER"]
identity = os.environ.get("ALU_EXPECTED_BUILD_ID", "")
if (not identity_header.is_file() or identity != manifest["native_identity"](ROOT)
        or identity_header.read_text(encoding="ascii") != manifest["identity_header"](identity)):
    raise RuntimeError("Missing or inconsistent clean-build identity; use scripts/build_engine_wheel.py")
dependencies.append(str(identity_header.relative_to(ROOT)))
policy = runpy.run_path(str(ROOT / "alu_build_policy.py"))
policy["validate_environment"]()
arch = os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1030")
if arch != "gfx1030":
    raise RuntimeError("The supported engine source-build target is gfx1030")

from setuptools import find_packages, setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, ROCM_HOME

if not torch.version.hip or not ROCM_HOME:
    raise RuntimeError("ALU requires ROCm-enabled PyTorch and the ROCm development SDK")
sdk = Path(ROCM_HOME)
if not (sdk / "bin/hipcc").is_file():
    raise RuntimeError("hipcc is missing from ROCM_HOME/bin")
# The existing precise-math policy uses Clang diagnostics. Do not override an
# explicitly selected host compiler; otherwise prefer the SDK's clang++.
if not os.environ.get("CXX"):
    clang = sdk / "lib/llvm/bin/clang++"
    if not clang.is_file():
        clang = sdk / "llvm/bin/clang++"
    if clang.is_file():
        os.environ["CXX"] = str(clang)


class AluBuildExtension(BuildExtension):
    def get_ext_filename(self, fullname):
        filename = super().get_ext_filename(fullname)
        # The explicit-path loaders use these two exact names, not SOABI names.
        if fullname.rsplit(".", 1)[-1] in manifest["FIXED_NAMES"]:
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
            if not suffix or not filename.endswith(suffix):
                raise RuntimeError("Unexpected Python extension suffix: " + filename)
            return filename[:-len(suffix)] + ".so"
        return filename


extensions = []
for name, sources in manifest["NATIVE_SOURCES"].items():
    qr = name.endswith(".qr_gfx1030_vllm034")
    flags = {"cxx": ["-include", str(identity_header)],
             "nvcc": ["--offload-arch=gfx1030"]}
    macros = []
    if qr:
        flags["nvcc"].append("-fno-gpu-rdc")
        macros = [("WITH_ROCM", "1"), ("USE_ROCM", "1"),
                  ("VLLM_TARGET_DEVICE", "rocm")]
    extensions.append(CUDAExtension(
        name, list(sources), depends=dependencies,
        define_macros=macros,
        extra_compile_args=policy["harden_extension_args"](flags, __file__),
    ))

setup(
    name="alu_attn",
    version=runpy.run_path(str(ROOT / "wheel/alu_attn/_version.py"))["__version__"],
    python_requires=">=3.12,<3.13",
    install_requires=["torch"],
    license="GPL-3.0-only",
    license_files=["LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/vLLM-Apache-2.0.txt", "LICENSES/flash-linear-attention-MIT.txt"],
    author="Faisal Biyari",
    package_dir={"": "wheel"},
    description="Linux/ROCm native inference kernels for RDNA2/gfx1030",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/FaisalBiyari/ALU",
    classifiers=["Operating System :: POSIX :: Linux", "Programming Language :: Python :: 3.12",
                 "Development Status :: 3 - Alpha"],
    packages=find_packages(where="wheel", include=["alu_attn", "alu_attn.*"]),
    include_package_data=False,
    zip_safe=False,
    entry_points={
        "vllm.platform_plugins": ["alu_attn = alu_attn.platform:platform_qualname"],
        "vllm.general_plugins": ["alu_attn = alu_attn.plugin:register_alu_plugins"],
    },
    ext_modules=extensions,
    cmdclass={"build_ext": AluBuildExtension},
)
