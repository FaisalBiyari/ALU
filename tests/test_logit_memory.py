# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import logit_memory as m


class LogitMemoryTests(unittest.TestCase):
    def baseline(self):
        return {"0000:01:00.0":{"total_bytes":32*m.GIB,"used_bytes":64*m.MIB}}

    def test_envelope_caps_batch_and_leaves_headroom(self):
        cell={"mbt":8192,"max_len":8192,"gmu":.85}
        prompts={"a":[1]*278,"b":[2]*20,"c":[3]*30}
        result=m.memory_envelope(cell,prompts,152000,self.baseline())
        self.assertEqual(result["max_num_batched_tokens"],512)
        self.assertEqual(result["max_model_len"],280)
        self.assertEqual(result["reserved_outside_profile_bytes"],m.GIB+32*512*152000)
        self.assertLessEqual(result["gpu_memory_utilization"],.85)
        self.assertFalse(result["enable_extensible_kv_cache"])
        with self.assertRaises(ValueError):
            m.memory_envelope(cell,prompts,152000,self.baseline(),batched_tokens=256)
        with self.assertRaises(ValueError):
            m.memory_envelope(cell,prompts,152000,self.baseline(),requested_gmu=.9)
        with self.assertRaises(ValueError):
            m.memory_envelope(cell,prompts,152000,self.baseline(),batched_tokens=4096)

    def test_low_memory_and_large_vocab_reduce_cap_without_retry(self):
        cell={"mbt":8192,"max_len":8192,"gmu":.85}
        prompts={"a":[1],"b":[2],"c":[3]}
        result=m.memory_envelope(cell,prompts,300000,self.baseline(),batched_tokens=2048)
        self.assertLess(result["gmu_cap"],.5)
        self.assertEqual(result["gpu_memory_utilization"],result["gmu_cap"])

    def test_drain_requires_three_stable_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            baseline=self.baseline()
            hot={k:dict(v,used_bytes=2*m.GIB) for k,v in baseline.items()}
            samples=iter([hot,baseline,hot,baseline,baseline,baseline])
            receipt=root/"memory.json"
            outcome=m.wait_memory_release(baseline,receipt,read=lambda:next(samples),
                                          idle=lambda:None,sleep=lambda _:None)
            self.assertEqual(outcome["stable_samples"],3)
            self.assertEqual(json.loads(receipt.read_text())["status"],"passed")
            with self.assertRaisesRegex(RuntimeError,"did not return"):
                m.wait_memory_release(baseline,receipt,timeout=0,read=lambda:hot,idle=lambda:None)
            self.assertEqual(json.loads(receipt.read_text())["status"],"failed")

    def test_memory_inventory_cannot_pass_empty_or_impossible_telemetry(self):
        baseline=self.baseline()
        key=next(iter(baseline))
        for invalid in ({}, {"invalid": baseline[key]},
                        {key:{"total_bytes":0,"used_bytes":0}},
                        {key:{"total_bytes":32*m.GIB,"used_bytes":-1}},
                        {key:{"total_bytes":32*m.GIB,"used_bytes":33*m.GIB}},
                        {key:{"total_bytes":32*m.GIB,"used_bytes":False}},
                        {key:{"total_bytes":32*m.GIB,"used_bytes":1.0}},
                        {key:{"used_bytes":0}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                m.memory_within(invalid,invalid)
        with self.assertRaises(ValueError):
            m.memory_within(baseline,{key:{"total_bytes":32*m.GIB,"used_bytes":-1}})
        high={key:{"total_bytes":32*m.GIB,"used_bytes":2*m.GIB}}
        with self.assertRaises(ValueError):
            m.memory_within(high,high)
        self.assertFalse(m.memory_within(baseline,high))

    def test_envelope_refuses_missing_or_undersized_tp_inventory(self):
        cell={"mbt":8192,"max_len":8192,"gmu":.85,"tp":2}
        prompts={"a":[1],"b":[2],"c":[3]}
        for rows in ({}, self.baseline()):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                m.memory_envelope(cell,prompts,1000,rows)

    def test_idle_inventory_and_residual_memory_fail_closed(self):
        with self.assertRaises(ValueError):
            m.idle_baseline(2,read=self.baseline,idle=lambda:None)
        hot={k:dict(v,used_bytes=2*m.GIB) for k,v in self.baseline().items()}
        with self.assertRaises(ValueError):
            m.idle_baseline(1,read=lambda:hot,idle=lambda:None)
        with self.assertRaises(ValueError):
            m.memory_within(self.baseline(),{})


if __name__=="__main__":
    unittest.main()
