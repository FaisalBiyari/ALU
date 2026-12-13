# SPDX-License-Identifier: GPL-3.0-only
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import compare_benchmark_results as m


class BenchmarkEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        context={k:"a"*64 for k in m.HASH_FIELDS}
        context.update(alu_commit="b"*40,host_commit=m.HOST_COMMIT,host_variant="stock",
                       dtype="float16",tp=4,graphs=True,quantization="none",
                       topology="xgmi",profile="tuned")
        self.plan={"schema":1,"context":context,
                   "case":{"input_lens":[128,256],"output_len":4,"request_rate":"inf",
                           "burstiness":1.0,"max_concurrency":1,"seed":42,"warmups":2},
                   "arms":{"reference":{"label":"compat","policy_sha256":"c"*64},
                           "candidate":{"label":"active","policy_sha256":"d"*64}},
                   "order":["reference","candidate","candidate","reference","reference","candidate"]}
        self.rows=[]
        for i,arm in enumerate(self.plan["order"]):
            factor=(2 if arm=="reference" else 1)+i*.01
            self.rows.append(self.result(factor))

    def result(self,factor):
        duration=2*factor
        return {"backend":"openai","endpoint_type":"openai","model_id":"fixture-model",
                "tokenizer_id":"fixture-tokenizer","num_prompts":2,"completed":2,"failed":0,
                "request_rate":"inf","burstiness":1.0,"max_concurrency":1,
                "input_lens":[128,256],"output_lens":[4,4],"errors":["",""],
                "duration":duration,"ttfts":[.1*factor,.15*factor],
                "latencies":[.4*factor,.5*factor],"queue_times":[0.,0.],
                "itls":[[.05*factor]*3,[.06*factor]*3],
                "total_input_tokens":384,"total_output_tokens":8,
                "request_throughput":2/duration,"output_throughput":8/duration,
                "total_token_throughput":392/duration}

    def write(self,path,value):
        data=json.dumps(value).encode()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def sealed(self):
        plan_path=self.root/"plan.json"
        plan_sha=self.write(plan_path,self.plan)
        items=[]
        for i,(arm,value) in enumerate(zip(self.plan["order"],self.rows,strict=True),1):
            run_id=f"run-{i:02d}"
            sha=self.write(self.root/(run_id+".json"),value)
            items.append({"id":run_id,"arm":arm,"result_sha256":sha,"review_receipt_sha256":"e"*64})
        inv_path=self.root/"inventory.json"
        inv_sha=self.write(inv_path,{"schema":1,"plan_sha256":plan_sha,"runs":items})
        return plan_path,plan_sha,inv_path,inv_sha

    def test_paired_results_recompute_metrics_and_preserve_repeats(self):
        result=m.compare(*self.sealed())
        self.assertEqual(result["status"],"analysis-only")
        self.assertEqual(len(result["runs"]),6)
        self.assertEqual(len(result["pairs"]),3)
        self.assertGreater(result["candidate_over_reference"]["output_throughput"]["median"],1)
        self.assertLess(result["candidate_over_reference"]["ttft_ms_p95"]["median"],1)
        self.assertIsNone(result["candidate_over_reference"]["queue_ms_p50"]["median"])
        self.assertAlmostEqual(result["runs"][0]["metrics"]["tpot_ms"]["p50"],
                               (0.6/3+0.7/3)*500)

    def test_reject_failed_truncated_mismatched_or_inconsistent_results(self):
        for key,bad in (("failed",1),("completed",1),("output_lens",[4,3]),
                        ("input_lens",[True,256]),("errors",["","timeout"]),
                        ("output_throughput",999),("ttfts",[0.1]),("latencies",[.001,.002]),
                        ("itls",[[],[]]),("queue_times",[0.,-1.]),("request_rate",2.)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                m.analyze_result(dict(self.rows[0],**{key:bad}),self.plan["case"])

    def test_tampered_or_reused_result_and_identity_drift(self):
        sealed=self.sealed()
        (self.root/"run-01.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            m.compare(*sealed)
        self.rows[1]["model_id"]="other"
        with self.assertRaisesRegex(ValueError,"model or tokenizer changed"):
            m.compare(*self.sealed())
        self.rows[1]=copy.deepcopy(self.rows[0])
        with self.assertRaisesRegex(ValueError,"reused"):
            m.compare(*self.sealed())

    def test_plan_predeclares_host_and_pair_order(self):
        for update in ({"host_commit":"0"*40},{"dtype":"bfloat16"},{"topology":"single"},
                       {"host_variant":"c16.9-lds-v4"},
                       {"host_variant":"c16.9-lds-v4","profile":"qualification","quantization":"gptq"}):
            plan=copy.deepcopy(self.plan)
            plan["context"].update(update)
            with self.assertRaises(ValueError):
                m.validate_plan(plan)
        plan=copy.deepcopy(self.plan)
        plan["order"]=["reference","candidate"]*3
        with self.assertRaisesRegex(ValueError,"run order"):
            m.validate_plan(plan)

    def test_missing_or_reordered_receipts_and_hashes(self):
        plan,psha,inv,isha=self.sealed()
        data=json.loads(inv.read_text())
        data["runs"][0]["arm"]="candidate"
        isha=self.write(inv,data)
        with self.assertRaisesRegex(ValueError,"reordered"):
            m.compare(plan,psha,inv,isha)
        data["runs"].pop()
        isha=self.write(inv,data)
        with self.assertRaisesRegex(ValueError,"inventory"):
            m.compare(plan,psha,inv,isha)


if __name__=="__main__":
    unittest.main()
