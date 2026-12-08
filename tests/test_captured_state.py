# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic rank receipts exercise the same inventory and state gates as the probe."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from captured_state import load_inventory, compare_inventories
from logit_memory import fingerprint


class CapturedStateTests(unittest.TestCase):
    def fixture(self,root,*,changed=False,untouched_changed=False,diverged=False,
                missing_reuse=False):
        folder=root/"rank-0"
        folder.mkdir(parents=True)
        rows=[]
        untouched=[]
        schedule={}
        def add(identity,kind,slot,role="after",reused=False,value=1.):
            name=f"state-{len(rows):04d}"
            raw=struct.pack("<ff",value,2.)
            (folder/(name+".f32le")).write_bytes(raw)
            row={"name":name,"layer":3,"kind":kind,"identity":identity,
                 "physical_slot":slot,"role":role,"reused":reused,"shape":[2],
                 "dtype":"float32","bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
            rows.append(row)
            return row
        for run,seq,prompt,slot in (("singleton/a","a",[1],1),
                                    ("singleton/b","b",[2],2),
                                    ("repeat/a","a",[1],3 if missing_reuse else 1)):
            batches=[]
            for phase in ("prefill","decode"):
                ids=prompt if phase=="prefill" else prompt+[99 if diverged and run=="repeat/a" else 10]
                hist=fingerprint(ids)
                identity={"run":run,"sequence":seq,"phase":phase,"prefix_sha256":hist}
                batches.append([{"name":seq,"phase":phase,"prefix_sha256":hist}])
                for kind in ("recurrent","convolution"):
                    add(identity,kind,slot,reused=run=="repeat/a" and phase=="prefill" and not missing_reuse,
                        value=1.2 if changed and run=="repeat/a" and kind=="recurrent" else 1.)
            schedule[run]=[{"rank":0,"label":run,"batches":batches}]
        for kind in ("recurrent","convolution"):
            identity={"run":"singleton/b","sequence":"b","phase":"decode",
                      "prefix_sha256":fingerprint([2,10])}
            before=add(identity,kind,2,role="untouched-before")
            after=add(identity,kind,2,role="untouched-after",
                      value=1.00001 if untouched_changed and kind=="recurrent" else 1.)
            untouched.append({"before":before["name"],"after":after["name"],
                              "during":{"run":"repeat/a","phase":"decode"},
                              "selected_slots":[3 if missing_reuse else 1],
                              "same_bytes":before["sha256"]==after["sha256"]})
        manifest={"schema":1,"rank":0,"tp":1,"layers":[3],"records":rows,
                  "untouched":untouched,"bytes":sum(r["bytes"] for r in rows)}
        raw=json.dumps(manifest).encode()
        (folder/"manifest.json").write_bytes(raw)
        return ({"schedule":schedule,"probe_manifests":[{"rank":0,
                    "manifest_sha256":hashlib.sha256(raw).hexdigest()}]},
                {"cell":{"tp":1},"gdn_layers":[3]})

    def test_aligned_states_require_reuse_and_untouched_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=load_inventory(root/"a",*self.fixture(root/"a"))
            b=load_inventory(root/"b",*self.fixture(root/"b"))
            self.assertEqual(compare_inventories(a,b)["status"],"bounded-state-gates-passed")
            c=load_inventory(root/"c",*self.fixture(root/"c",missing_reuse=True))
            self.assertEqual(compare_inventories(a,c)["status"],"failed")

    def test_numerical_self_and_exact_untouched_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=load_inventory(root/"a",*self.fixture(root/"a"))
            b=load_inventory(root/"b",*self.fixture(root/"b",changed=True))
            result=compare_inventories(a,b)
            self.assertEqual(result["status"],"failed")
            self.assertIsNotNone(result["first_failed_logical_record"])
            self.assertTrue(any(r["status"]=="failed" for r in result["self_comparisons"]["active"]))
            c=load_inventory(root/"c",*self.fixture(root/"c",untouched_changed=True))
            self.assertEqual(compare_inventories(a,c)["status"],"failed")

    def test_history_divergence_and_file_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=load_inventory(root/"a",*self.fixture(root/"a"))
            args=self.fixture(root/"b",diverged=True)
            b=load_inventory(root/"b",*args)
            result=compare_inventories(a,b)
            self.assertEqual(result["status"],"failed")
            self.assertTrue(any(r["status"]=="not-aligned" for r in result["records"]))
            (root/"b"/"rank-0"/"state-0000.f32le").write_bytes(b"x")
            with self.assertRaises(ValueError):
                load_inventory(root/"b",*args)


if __name__=="__main__":
    unittest.main()
