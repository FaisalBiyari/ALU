# SPDX-License-Identifier: GPL-3.0-only
"""CPU fixtures for complete, topology-specific private plan generation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from prepare_dual_host_plan import plans,snapshot,campaign_tasks,MODEL_NAMES
from run_serving_matrix import read_plan,arm_controls


class DualHostPlanTests(unittest.TestCase):
    def setUp(self):
        self.baseline=json.loads((ROOT/"tests/serving_matrix.example.json").read_text())
        self.gemma=json.loads((ROOT/"tests/gemma_serving_matrix.example.json").read_text())
        self.models={**self.baseline["models"],**self.gemma["models"]}
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_complete_sealed_plans_and_topology_controls(self):
        for topology,arm in (("xgmi","qr-host-clique"),("pcie","qr-peer-link")):
            generated=plans(self.models,topology,self.baseline,self.gemma)
            self.assertEqual(len(generated["qr-topology"]["cells"]),10)
            self.assertEqual("qr-fenced-control" in generated,topology=="xgmi")
            for name,plan in generated.items():
                path=self.root/(name+".json")
                path.write_text(json.dumps(plan))
                self.assertEqual(read_plan(path,4),plan)
            cells=generated["qwen-mistral"]["cells"]
            self.assertEqual(cells[:len(self.baseline["cells"])],self.baseline["cells"])
            self.assertTrue({"S10e2","S10g2","S01g","S02g","S08i"}<={c["id"] for c in cells})
            for cell in generated["qr-topology"]["cells"]:
                self.assertEqual(cell["arms"],["compat","active","qr-reference",arm])
                self.assertEqual(arm_controls(cell,arm)["ALU_QR_ALLOW_PCIE"],
                                 "1" if topology=="pcie" else "0")
                self.assertEqual(arm_controls(cell,arm)["ALU_QR_SERIALIZED_GRAPH"],
                                 "1" if cell["graphs"] else "0")
            tasks=campaign_tasks(topology)
            self.assertEqual(tasks["qwen-actual-gdn-states"]["priority"],"required")
            self.assertTrue(all(t["status"]=="not-tested" for t in tasks.values()))

    def test_snapshot_requires_complete_inventory_and_rejects_directory_symlink(self):
        model=self.root/"model"
        model.mkdir()
        (model/"config.json").write_text("{}")
        with self.assertRaises(ValueError):
            snapshot(model,self.models["qwen-fp16"])
        (model/"weights.safetensors").write_bytes(b"fixture")
        (model/"tokenizer.json").write_text("{}")
        spec=snapshot(model,self.models["qwen-fp16"])
        self.assertEqual(set(spec["files"]),{"config.json","weights.safetensors","tokenizer.json"})
        self.assertFalse(spec["int4"])
        (model/"linked-dir").symlink_to(self.root,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,"directory symlink"):
            snapshot(model,self.models["qwen-fp16"])


if __name__=="__main__":
    unittest.main()
