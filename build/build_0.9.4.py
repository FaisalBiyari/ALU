#!/usr/bin/env python3
"""Build alu_attn-0.9.4 wheel = canonical 0.9.3 wheel (UNTOUCHED) + from-scratch
gfx1030 GDN fwd_h ext + gdn_hybrid OOT module + 0.9.4 plugin (adds the
GDN_PREFILL part). Surgical, never re-builds the _C/skinny/quickreduce/fusednorm.
The 0.9.3 wheel is a read-only input (clone-first: a fresh copy is the base).
Runs on -01 (gfx1030).
Output: /home/faisal/build_094/alu_attn-0.9.4-cp313-cp313-linux_x86_64.whl
"""
import hashlib, os, re, shutil, subprocess, zipfile

SRC_WHL = "/home/faisal/build_093revC/alu_attn-0.9.3-cp313-cp313-linux_x86_64.whl"
HIP = "/home/faisal/gdn_fwd_h.hip"
PLUGIN = "/home/faisal/plugin_094.py"
HYBRID = "/home/faisal/alu_attn_gdn_hybrid.py"
OUT_DIR = "/home/faisal/build_094"
OUT_WHL = os.path.join(OUT_DIR, "alu_attn-0.9.4-cp313-cp313-linux_x86_64.whl")
NEW_VER = "0.9.4"
OLD_VER = "0.9.3"
OLD_DI = "alu_attn-0.9.3.dist-info"
NEW_DI = "alu_attn-0.9.4.dist-info"
SO_SRC = os.path.join(OUT_DIR, "gdn_fwd_h_ext.cpython-313-x86_64-linux-gnu.so")

assert os.path.exists(SRC_WHL), "base 0.9.3 wheel missing"
for f in (HIP, PLUGIN, HYBRID):
    assert os.path.exists(f), "missing input: %s" % f
os.makedirs(OUT_DIR, exist_ok=True)
# clone-first: fresh copy of the canonical 0.9.3 wheel (the original is read-only)
WHL = os.path.join(OUT_DIR, "base_093_copy.whl")
shutil.copyfile(SRC_WHL, WHL)
shutil.copyfile(HIP, os.path.join(OUT_DIR, "gdn_fwd_h.hip"))

# ---- compile the from-scratch gfx1030 fwd_h ext via torch cpp_extension.load
# (the proven path — same flags the passing in-process proof used; handles all
# torch/pybind11/rocm include paths automatically). Run under the ROCm venv. ----
v = "/sync/venvs/vllm-rocm-STOCK-0.31.0-D"
env = dict(os.environ,
           ROCM_HOME=v + "/lib/python3.13/site-packages/_rocm_sdk_devel",
           LD_LIBRARY_PATH=(v + "/lib/python3.13/site-packages/_rocm_sdk_devel/lib:"
                            + v + "/lib/python3.13/site-packages/_rocm_sdk_core/lib:"
                            + v + "/lib/python3.13/site-packages/lib"),
           HSA_OVERRIDE_GFX_VERSION="10.3.0", PYTORCH_ROCM_ARCH="gfx1030")
r = subprocess.run([
    v + "/bin/python", "-c",
    "import sys; from torch.utils.cpp_extension import load; "
    "so=load(name='gdn_fwd_h_ext', sources=['" + os.path.join(OUT_DIR, "gdn_fwd_h.hip") + "'], "
    "extra_cflags=['-O2','-std=c++17'], "
    "extra_cuda_cflags=['-O2','--offload-arch=gfx1030'], verbose=True); "
    "import shutil,sys; shutil.copyfile(so.__file__, sys.argv[1]); "
    "print('COMPILED_SO', so.__file__)", SO_SRC],
    capture_output=True, text=True, env=env)
if r.returncode != 0 or not os.path.exists(SO_SRC):
    print("COMPILE FAIL (rc=%d)" % r.returncode)
    print((r.stderr or r.stdout)[-3000:])
    raise SystemExit(1)
assert os.path.getsize(SO_SRC) > 100000, "suspicious .so size"
print("compiled gdn_fwd_h_ext.so: %d bytes" % os.path.getsize(SO_SRC))

sha = lambda b: hashlib.sha256(b).hexdigest()
zin = zipfile.ZipFile(WHL)
records = []

with zipfile.ZipFile(OUT_WHL, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        name = item.filename
        if name.startswith(OLD_DI + "/"):
            leaf = name.split("/")[-1]
            if leaf in ("WHEEL", "RECORD", "entry_points.txt"):
                continue  # re-emitted fresh below
            name = NEW_DI + "/" + name[len(OLD_DI + "/"):]
        data = zin.read(item.filename)
        # version bump
        data = re.sub(rb"Version: " + OLD_VER.encode(),
                      (b"Version: " + NEW_VER.encode()), data)
        data = data.replace(("alu_attn-" + OLD_VER).encode(),
                            ("alu_attn-" + NEW_VER).encode())
        # 0.9.4 plugin (adds the GDN_PREFILL part) replaces the 0.9.3 one
        if name == "alu_attn/plugin.py":
            data = open(PLUGIN, "rb").read()
        zout.writestr(name, data)
        records.append((name, sha(data), ""))

    # ADD the 0.9.4 GDN fwd_h ext + OOT module
    for arc, path in (("alu_attn/gdn_fwd_h_ext.cpython-313-x86_64-linux-gnu.so",
                       SO_SRC),
                      ("alu_attn/gdn_hybrid.py", HYBRID)):
        b = open(path, "rb").read()
        zout.writestr(arc, b)
        records.append((arc, sha(b), ""))

    # entry_points unchanged (general_plugins already present in 0.9.3)
    zout.writestr(NEW_DI + "/entry_points.txt", zin.read(OLD_DI + "/entry_points.txt"))
    records.append((NEW_DI + "/entry_points.txt",
                    sha(zin.read(OLD_DI + "/entry_points.txt")), ""))
    zout.writestr(NEW_DI + "/WHEEL",
                  ("Wheel-Version: 1.0\nGenerator: alu-0.9.4-gdn-fwd-h-surgical\n"
                   "Root-Is-Purelib: false\nTag: cp313-cp313-linux_x86_64\n").encode())
    rec = records + [(NEW_DI + "/RECORD", "", "")]
    zout.writestr(NEW_DI + "/RECORD",
                  "".join("%s,%s,%s\n" % (n, h, l) for (n, h, l) in rec))
zin.close()

# ---- verify ----
z = zipfile.ZipFile(OUT_WHL)
names = z.namelist()
sos = [n for n in names if n.endswith(".so")]
has_new = all(any(x in n for n in names) for x in
              ("gdn_hybrid.py", "gdn_fwd_h_ext.", "plugin.py"))
# 0.9.4 plugin must contain the GDN part
plug_ok = b"_register_gdn_prefill" in z.read("alu_attn/plugin.py")
print("wheel:     ", OUT_WHL)
print("size       : %d bytes" % os.path.getsize(OUT_WHL))
print(".so        : %s" % sos)
print("new present:", has_new, "| plugin has GDN part:", plug_ok)
print("METADATA   :", [l for l in z.read(NEW_DI + "/METADATA").decode().splitlines()
                     if l.startswith("Version")])
print("wheel sha256:", sha(open(OUT_WHL, "rb").read()))
print("ext sha256  :", sha(open(SO_SRC, "rb").read()))
print("BUILD OK" if (has_new and plug_ok) else "BUILD INCOMPLETE")
