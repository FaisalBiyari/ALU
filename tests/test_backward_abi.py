# SPDX-License-Identifier: GPL-3.0-only
"""CPU checks of the actual shared C16-F01 ABI and batch rebase helper."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BackwardABITests(unittest.TestCase):
    def test_compiled_abi_and_batch_rebase(self):
        source = r'''
#include "csrc/alu_backward_params.hpp"
#include <cassert>
int main() {
    BwdParams p{};
    assert(p.probe == 0);
    assert(alu_backward::fp16_multibatch(0,2));
    assert(!alu_backward::fp16_multibatch(0,1));
    assert(!alu_backward::fp16_multibatch(1,2));
    assert(!alu_backward::fp16_multibatch(2,2));
    char q[4096]{}, k[4096]{}, v[4096]{}, o[4096]{}, go[4096]{};
    char dq[4096]{}, dk[4096]{}, dv[4096]{};
    float lse[256]{}, dsum[256]{}, alibi[4]{};
    p.Q=q; p.K=k; p.V=v; p.O=o; p.dO=go; p.dQ=dq; p.dK=dk; p.dV=dv;
    p.lse=lse; p.dsum=dsum; p.alibi=alibi;
    p.qs={101,11,7}; p.ks={103,13,5}; p.vs={107,17,3};
    p.os={109,19,7}; p.dos={113,23,11};
    p.dqs={127,29,7}; p.dks={131,31,5}; p.dvs={137,37,3};
    p.B=4; p.Hq=4; p.Hk=2; p.SQ=7; p.SK=9; p.D=16; p.gqa=2;
    p.scale=.25f; p.softcap=.7f; p.causal=1; p.win_left=2; p.win_right=0;
    p.dropout=1; p.drop_seed=0x123456789abcULL; p.dropout_p=.125f; p.keep_scale=1.f;
    for (std::size_t esz : {2u,4u}) {
        for (int b=0;b<p.B;++b) {
            auto r=alu_backward::batch_slice(p,b,esz);
            assert(r.B==1 && r.Hq==p.Hq && r.Hk==p.Hk && r.SQ==p.SQ && r.SK==p.SK && r.D==p.D);
            assert(r.Q==q+b*101*esz && r.K==k+b*103*esz && r.V==v+b*107*esz);
            assert(r.O==o+b*109*esz && r.dO==go+b*113*esz);
            assert(r.dQ==dq+b*127*esz && r.dK==dk+b*131*esz && r.dV==dv+b*137*esz);
            assert(r.lse==lse+b*28 && r.dsum==dsum+b*28);
            assert(r.qs.b==p.qs.b && r.qs.h==p.qs.h && r.qs.s==p.qs.s);
            assert(r.dvs.b==p.dvs.b && r.dvs.h==p.dvs.h && r.dvs.s==p.dvs.s);
            assert(r.alibi==alibi && r.drop_seed==p.drop_seed && r.probe==0);
            assert(r.gqa==p.gqa && r.scale==p.scale && r.softcap==p.softcap);
            assert(r.causal==p.causal && r.win_left==p.win_left && r.win_right==p.win_right);
            assert(r.dropout==p.dropout && r.dropout_p==p.dropout_p && r.keep_scale==p.keep_scale);
        }
    }
    assert(p.B==4 && p.Q==q && p.dQ==dq && p.lse==lse);
    for (int b : {-1,4}) {
        bool rejected=false;
        try { (void)alu_backward::batch_slice(p,b,2); }
        catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    bool rejected=false;
    try { (void)alu_backward::batch_slice(p,0,1); }
    catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "check.cpp"
            exe = Path(tmp) / "check"
            src.write_text(source)
            subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT), str(src), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_single_declaration_and_production_gate(self):
        host = (ROOT / "csrc/fa_iface.h").read_text()
        hip = (ROOT / "kernels/backward.hip").read_text()
        dispatch = (ROOT / "csrc/dispatch.cpp").read_text()
        self.assertIn('#include "alu_backward_params.hpp"', host)
        self.assertIn('#include "../csrc/alu_backward_params.hpp"', hip)
        self.assertNotIn("struct BwdParams {", host)
        self.assertNotIn("struct BwdParams {", hip)
        bwd = dispatch.split("static std::vector<torch::Tensor> bwd(",1)[1].split("// ============================ VARLEN",1)[0]
        self.assertLess(bwd.index('alu::env_flag("ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD")'),
                        bwd.index("torch::empty_like(q)"))
        self.assertIn("pr.probe=0", bwd)
        self.assertIn("alu_backward::batch_slice(pr, batch, 2)", hip)
        self.assertIn("ATTENTION_BACKWARD_ABI", dispatch)


if __name__ == "__main__":
    unittest.main()
