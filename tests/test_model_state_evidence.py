# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for aligned model-state evidence, no actual model capture."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_model_state import compare, read_plan, state_metrics


class StateEvidenceTests(unittest.TestCase):
    def fixture(self):
        plan={"schema":1,"commit":"a"*40,"model_fingerprint":"b"*64,"stack_fingerprint":"c"*64,
              "engine_sha256":"d"*64,"addon_sha256":"e"*64,"instrumentation_sha256":"f"*64,
              "tp":1,"records":{}}
        for kind in ("recurrent","convolution"):
            for step,phase in enumerate(("prefill","decode","reuse","untouched-before","untouched-after")):
                name=kind+"-"+phase
                plan["records"][name]={"rank":0,"layer":3,"sequence":"seqA","phase":phase,"step":step,
                    "kind":kind,"shape":[2],"dtype":"float32","prefix_sha256":"b"*64,
                    "unchanged_from":kind+"-untouched-before" if phase=="untouched-after" else None}
        raw=json.dumps(plan).encode()
        digest=hashlib.sha256(raw).hexdigest()
        return read_plan(raw,digest),digest

    def write_capture(self,root,plan,digest,arm,changed=None):
        root.mkdir()
        manifest={"schema":1,"arm":arm,"plan_sha256":digest,"records":{}}
        for name in plan["records"]:
            raw=struct.pack("<ff",1.00001 if name==changed else 1.,2.)
            (root/(name+".f32le")).write_bytes(raw)
            manifest["records"][name]=hashlib.sha256(raw).hexdigest()
        (root/"manifest.json").write_text(json.dumps(manifest))

    def test_aligned_and_exact_untouched(self):
        plan,digest=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            a,b,c=(Path(tmp)/x for x in ("a","b","c"))
            self.write_capture(a,plan,digest,"compat")
            self.write_capture(b,plan,digest,"active")
            self.assertEqual(compare(plan,digest,a,b)["status"],"bounded-state-gates-passed")
            self.write_capture(c,plan,digest,"active",changed="recurrent-untouched-after")
            outcome=compare(plan,digest,a,c)
            self.assertEqual(outcome["records"]["recurrent-untouched-after"]["status"],"passed")
            self.assertEqual(outcome["untouched"]["recurrent-untouched-after"]["active"]["status"],"failed")
            self.assertEqual(outcome["status"],"failed")
            (b/"recurrent-decode.f32le").write_bytes(b"x")
            with self.assertRaises(ValueError):
                compare(plan,digest,a,b)

    def test_sealed_inventory_must_cover_phases_and_ranks(self):
        plan,_=self.fixture()
        for change in ("missing","rank","duplicate"):
            plan,_=self.fixture()
            if change=="missing":
                del plan["records"]["recurrent-decode"]
            elif change=="rank":
                plan["tp"]=2
            else:
                plan["records"]["copy"]=plan["records"]["recurrent-decode"]
            raw=json.dumps(plan).encode()
            with self.assertRaises(ValueError):
                read_plan(raw,hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            read_plan(b"{}","a"*64)

    def test_state_tolerance_and_nonfinite(self):
        self.assertEqual(state_metrics([1.],[1.00001],"recurrent")["status"],"passed")
        self.assertEqual(state_metrics([1.],[1.00001],"recurrent",exact=True)["status"],"failed")
        self.assertEqual(state_metrics([1.],[1.5],"recurrent")["status"],"failed")
        self.assertEqual(state_metrics([-0.],[0.],"recurrent",exact=True)["status"],"failed")
        with self.assertRaises(ValueError):
            state_metrics([1.],[float("nan")],"convolution")


if __name__=="__main__":
    unittest.main()
