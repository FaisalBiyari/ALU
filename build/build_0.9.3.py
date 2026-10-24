#!/usr/bin/env python3
"""Build alu_attn-0.9.3 (rev-C) wheel = 0.9.2 wheel + norm rev-C.
Surgical (like 0.9.2): the 0.9.2 _C/skinny are proven byte-identical; 0.9.3 only
ADDS the standalone fusednorm ext + 3 py modules + a vllm.general_plugins EP.
Never re-builds the _C. Runs on -01.
Output: /home/faisal/build_093revC/alu_attn-0.9.3-cp313-cp313-linux_x86_64.whl
"""
import hashlib, os, re, zipfile

BASE_WHL = "/home/faisal/build_092/alu_attn-0.9.2-cp313-cp313-linux_x86_64.whl"
SO = "/home/faisal/revc_test_pkg2/alu_attn/fusednorm_ext.cpython-313-x86_64-linux-gnu.so"
FN = "/home/faisal/revc_test_pkg2/alu_attn/fusednorm.py"
OOT = "/home/faisal/revc_test_pkg2/alu_attn/oot_norm.py"
PLUG = "/home/faisal/revc_test_pkg2/alu_attn/plugin.py"
WIN = "/home/faisal/revc_test_pkg2/alu_attn/triton_winners.py"
OUT_DIR = "/home/faisal/build_093revC"
OUT_WHL = os.path.join(OUT_DIR, "alu_attn-0.9.3-cp313-cp313-linux_x86_64.whl")
NEW_VER = "0.9.3"
OLD_DI = "alu_attn-0.9.2.dist-info"
NEW_DI = "alu_attn-0.9.3.dist-info"

assert os.path.exists(BASE_WHL), "base 0.9.2 wheel missing"
for f in (SO, FN, OOT, PLUG, WIN):
    assert os.path.exists(f), "missing input: %s" % f
os.makedirs(OUT_DIR, exist_ok=True)

sha = lambda b: hashlib.sha256(b).hexdigest()
zin = zipfile.ZipFile(BASE_WHL)
records = []

# the new entry_points.txt (keep platform_plugins; ADD general_plugins for the
# norm OOT registration).
NEW_EP = (
    "[vllm.platform_plugins]\n"
    "alu_attn = alu_attn.platform:platform_qualname\n"
    "[vllm.general_plugins]\n"
    "alu_attn = alu_attn.plugin:register_alu_plugins\n"
).encode()

with zipfile.ZipFile(OUT_WHL, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        name = item.filename
        if name.startswith(OLD_DI + "/"):
            leaf = name.split("/")[-1]
            if leaf in ("WHEEL", "RECORD", "entry_points.txt"):
                continue  # re-emitted fresh below
            name = NEW_DI + "/" + name[len(OLD_DI + "/"):]
        data = zin.read(item.filename)
        if name == NEW_DI + "/METADATA":
            data = re.sub(rb"Version: 0\.9\.2", ("Version: %s" % NEW_VER).encode(), data)
        elif name.startswith(NEW_DI + "/"):
            data = data.replace(b"alu_attn-0.9.2", ("alu_attn-%s" % NEW_VER).encode())
        zout.writestr(name, data)
        records.append((name, sha(data), ""))

    # ADD the rev-C modules + ext
    for arc, path in (("alu_attn/fusednorm.py", FN),
                      ("alu_attn/oot_norm.py", OOT),
                      ("alu_attn/plugin.py", PLUG),
                      ("alu_attn/triton_winners.py", WIN),
                      ("alu_attn/fusednorm_ext.cpython-313-x86_64-linux-gnu.so", SO)):
        b = open(path, "rb").read()
        zout.writestr(arc, b)
        records.append((arc, sha(b), ""))

    # fresh entry_points (with the general_plugins EP)
    ep_name = NEW_DI + "/entry_points.txt"
    zout.writestr(ep_name, NEW_EP)
    records.append((ep_name, sha(NEW_EP), ""))
    # fresh WHEEL
    zout.writestr(NEW_DI + "/WHEEL",
                  ("Wheel-Version: 1.0\nGenerator: alu-0.9.3revC-surgical\n"
                   "Root-Is-Purelib: false\nTag: cp313-cp313-linux_x86_64\n").encode())
    # fresh RECORD (3-field; RECORD itself empty hash)
    rec = records + [(NEW_DI + "/RECORD", "", "")]
    zout.writestr(NEW_DI + "/RECORD",
                  "".join("%s,%s,%s\n" % (n, h, l) for (n, h, l) in rec))

# ---- verify ----
z = zipfile.ZipFile(OUT_WHL)
names = z.namelist()
sos = [n for n in names if n.endswith(".so")]
has_new = all(any(x in n for n in names) for x in
              ("fusednorm.py", "oot_norm.py", "plugin.py", "fusednorm_ext."))
print("wheel:", OUT_WHL)
print("size : %d bytes" % os.path.getsize(OUT_WHL))
print(".so  : %s" % sos)
print("new modules present:", has_new)
print("entry_points:\n" + z.read(NEW_DI + "/entry_points.txt").decode())
print("METADATA Version line:", [l for l in z.read(NEW_DI + "/METADATA").decode().splitlines() if l.startswith("Version")])

# sha256 of the wheel + the ext for the record
print("wheel sha256:", sha(open(OUT_WHL, "rb").read()))
print("ext sha256  :", sha(open(SO, "rb").read()))
print("BUILD OK" if has_new else "BUILD INCOMPLETE")
