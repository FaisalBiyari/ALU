"""kstats.py — registers/LDS/spills for a specific kernel instantiation from ISA.

WHY THIS IS A SEPARATE FILE. Metadata in .s is a YAML list whose fields are ALPHABETICAL:

    .name:            <kernel name>
    .private_segment_fixed_size: ...
    .sgpr_count: ...
    .symbol: ...
    .vgpr_count: ...

So `.vgpr_count` appears AFTER `.name`. Reading it with `grep -B30 '.name: <kernel>'`
therefore picked up numbers from a NEIGHBORING kernel. That created a false half-day
"regression" hunt: adding new head_dim variants changed record ordering and therefore
changed the neighbor. The instrument was wrong, not the code.

Run:

    hipcc -std=c++20 -O3 -fno-fast-math -fno-finite-math-only -ffp-contract=on ... -S -o /tmp/t.s
    python lab/kstats.py /tmp/t.s fa_forward_k          # all instantiations matching substring
    python lab/kstats.py /tmp/t.s <full_mangled_name>

Hot forward kernel (fp16, HD=128, BR=128, BC=64, G=1, CAUSAL, FEAT=off) —
baseline on 2026-07-20: VGPR 227, spills 0, SGPR 48, LDS 65536.
"""
import re
import sys

FIELDS = ("vgpr_count", "vgpr_spill_count", "sgpr_count", "sgpr_spill_count",
          "group_segment_fixed_size", "private_segment_fixed_size")


def stats(text, name):
    """Read values FROM the named kernel record (scan forward from .name, not backward)."""
    i = text.find(".name:")
    out = None
    while i >= 0:
        line_end = text.find("\n", i)
        if name in text[i:line_end]:
            seg = text[i:i + 4000]
            out = {}
            for f in FIELDS:
                m = re.search(r"\." + f + r":\s*(\d+)", seg)
                out[f] = int(m.group(1)) if m else None
            return out
        i = text.find(".name:", line_end)
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    text = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
    pat = sys.argv[2]
    names = sorted({m.group(1) for m in re.finditer(r"\.name:\s+(\S+)", text) if pat in m.group(1)})
    if not names:
        print(f"kernels matching substring {pat!r} not found")
        return 1
    for n in names:
        s = stats(text, n)
        sp = s["vgpr_spill_count"]
        flag = "  <-- SPILLS" if sp else ""
        print(f"  VGPR {s['vgpr_count']:>4}  spills {sp:>3}  SGPR {s['sgpr_count']:>4}  "
              f"LDS {s['group_segment_fixed_size']:>6}  scratch {s['private_segment_fixed_size']:>5}"
              f"  {n}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
