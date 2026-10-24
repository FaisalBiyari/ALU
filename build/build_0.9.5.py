#!/usr/bin/env python3
"""Build alu_attn-0.9.5 wheel = canonical 0.9.4 wheel (UNTOUCHED) + from-scratch
gfx1030 SwiGLU ext (siluact_ext.so) + siluact.py (opaque vllm.alu_siluact op) +
oot_act.py (OOT CustomOp swap) + 0.9.5 plugin (adds the ACT part).
Surgical, never re-builds the _C/skinny/quickreduce/fusednorm/gdn_fwd_h.
The 0.9.4 wheel is a read-only input (clone-first: a fresh copy is the base).
Mirrors build_094.py's proven structure. Runs on -01 (gfx1030).
Output: /home/faisal/build_095/alu_attn-0.9.5-cp313-cp313-linux_x86_64.whl
"""
import hashlib, os, re, shutil, subprocess, zipfile

SRC_WHL = "/home/faisal/build_094/alu_attn-0.9.4-cp313-cp313-linux_x86_64.whl"
HIP = "/home/faisal/alu_siluact.hip"
PLUGIN = "/home/faisal/plugin_095.py"
SILUACT = "/home/faisal/alu_attn_siluact.py"
OOT_ACT = "/home/faisal/alu_attn_oot_act.py"
OUT_DIR = "/home/faisal/build_095"
OUT_WHL = os.path.join(OUT_DIR, "alu_attn-0.9.5-cp313-cp313-linux_x86_64.whl")
NEW_VER = "0.9.5"
OLD_VER = "0.9.4"
OLD_DI = "alu_attn-0.9.4.dist-info"
NEW_DI = "alu_attn-0.9.5.dist-info"
SO_SRC = os.path.join(OUT_DIR, "siluact_ext.cpython-313-x86_64-linux-gnu.so")

assert os.path.exists(SRC_WHL), "base 0.9.4 wheel missing"
for f in (HIP, PLUGIN, SILUACT, OOT_ACT):
    assert os.path.exists(f), "missing input: %s" % f
os.makedirs(OUT_DIR, exist_ok=True)
# clone-first: fresh copy of the canonical 0.9.4 wheel (the original is read-only)
WHL = os.path.join(OUT_DIR, "base_094_copy.whl")
shutil.copyfile(SRC_WHL, WHL)
shutil.copyfile(HIP, os.path.join(OUT_DIR, "alu_siluact.hip"))

# ---- compile the from-scratch gfx1030 siluact ext (proven path, as 0.9.4) ----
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
    "so=load(name='siluact_ext', sources=['" + os.path.join(OUT_DIR, "alu_siluact.hip") + "'], "
    "extra_cflags=['-O2','-std=c++17'], "
    "extra_cuda_cflags=['-O2','--offload-arch=gfx1030'], verbose=True); "
    "import shutil,sys; shutil.copyfile(so.__file__, sys.argv[1]); "
    "print('COMPILED_SO', so.__file__)", SO_SRC],
    capture_output=True, text=True, env=env)
if r.returncode != 0 or not os.path.exists(SO_SRC):
    print("COMPILE FAIL (rc=%d)" % r.returncode)
    print((r.stderr or r.stdout)[-3000:])
    raise SystemExit(1)
assert os.path.getsize(SO_SRC) > 50000, "suspicious .so size"
print("compiled siluact_ext.so: %d bytes" % os.path.getsize(SO_SRC))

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
        # version bump (METADATA passes through the loop, as 0.9.4 does)
        data = re.sub(rb"Version: " + OLD_VER.encode(),
                      (b"Version: " + NEW_VER.encode()), data)
        data = data.replace(("alu_attn-" + OLD_VER).encode(),
                            ("alu_attn-" + NEW_VER).encode())
        # 0.9.5 plugin (adds the ACT part) replaces the 0.9.4 one
        if name == "alu_attn/plugin.py":
            data = open(PLUGIN, "rb").read()
        zout.writestr(name, data)
        records.append((name, sha(data), ""))

    # ADD the 0.9.5 ACT ext + OOT modules
    for arc, path in (
        ("alu_attn/siluact_ext.cpython-313-x86_64-linux-gnu.so", SO_SRC),
        ("alu_attn/siluact.py", SILUACT),
        ("alu_attn/oot_act.py", OOT_ACT),
    ):
        b = open(path, "rb").read()
        zout.writestr(arc, b)
        records.append((arc, sha(b), ""))

    # entry_points unchanged (both EPs already present in 0.9.4)
    zout.writestr(NEW_DI + "/entry_points.txt",
                  zin.read(OLD_DI + "/entry_points.txt"))
    records.append((NEW_DI + "/entry_points.txt",
                    sha(zin.read(OLD_DI + "/entry_points.txt")), ""))
    zout.writestr(NEW_DI + "/WHEEL",
                  ("Wheel-Version: 1.0\nGenerator: alu-0.9.5-act-surgical\n"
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
              ("siluact.py", "siluact_ext.", "oot_act.py", "plugin.py"))
# 0.9.5 plugin must contain BOTH the GDN part (inherited) and the ACT part
plug = z.read("alu_attn/plugin.py")
plug_ok = b"_register_act" in plug and b"_register_gdn_prefill" in plug
print("wheel:      ", OUT_WHL)
print("size       : %d bytes" % os.path.getsize(OUT_WHL))
print(".so        : %s" % sos)
print("new present:", has_new, "| plugin ACT+GDN parts:", plug_ok)
print("METADATA   :", [l for l in z.read(NEW_DI + "/METADATA").decode().splitlines()
                     if l.startswith("Version")])
print("wheel sha256:", sha(open(OUT_WHL, "rb").read()))
print("ext sha256  :", sha(open(SO_SRC, "rb").read()))
print("BUILD OK" if (has_new and plug_ok) else "BUILD INCOMPLETE")
