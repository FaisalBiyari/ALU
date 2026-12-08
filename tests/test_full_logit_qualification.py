# SPDX-License-Identifier: GPL-3.0-only
"""Full-logit evidence contract tests using fake host responses."""
from pathlib import Path
import hashlib
import json
import tempfile
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_full_logit_qualification import (extract_vector, extract_output, compare_output, validate_prompts,
                                          compare_receipts, targeted_metrics)
from logit_memory import fingerprint
from model_numerics import POLICY
from qualification_runtime import save_json


class FullLogitEvidenceTests(unittest.TestCase):
    def entries(self):
        return {i:SimpleNamespace(logprob=float(i)) for i in range(12)}

    def test_full_vocabulary_not_topk_or_nonfinite(self):
        self.assertEqual(extract_vector(self.entries(),12),list(map(float,range(12))))
        for wrong in ({0:SimpleNamespace(logprob=1.)},dict(self.entries(),bad=0),
                      {i:SimpleNamespace(logprob=float("nan")) for i in range(12)}):
            with self.assertRaises(ValueError):
                extract_vector(wrong,12)

    def test_decode_rows_never_compare_after_divergence(self):
        a={"prompt_ids":[1,2],"token_ids":[11,10],"raw_logits":[list(range(12)),list(range(12))]}
        b={"prompt_ids":[1,2],"token_ids":[10,11],"raw_logits":[list(range(12)),[float("nan")]*12]}
        self.assertEqual(compare_output(a,a,strict=True)["status"],"passed")
        b["raw_logits"][1]=[0.]*12
        result=compare_output(a,b)
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["steps"][1]["status"],"not-aligned")
        b["prompt_ids"]=[1,3]
        with self.assertRaisesRegex(ValueError,"unaligned"):
            compare_output(a,b)

    def test_extract_actual_prompt_and_two_decode_steps(self):
        choice=SimpleNamespace(token_ids=[11,11],finish_reason="length",logprobs=[self.entries(),self.entries()])
        output=SimpleNamespace(prompt_token_ids=[1,2],finished=True,outputs=[choice])
        self.assertEqual(extract_output(output,[1,2],12)["token_ids"],[11,11])
        with self.assertRaises(ValueError):
            extract_output(output,[1,3],12)
        choice.logprobs.pop()
        with self.assertRaises(ValueError):
            extract_output(output,[1,2],12)

    def test_prompt_bound_and_identity(self):
        self.assertEqual(validate_prompts({"a":[1],"b":[2],"c":[3]},512),{"a":[1],"b":[2],"c":[3]})
        for invalid in ({"a":[1],"b":[1],"c":[2]},{"a":[1],"b":[2],"c":[3]*511},
                        {"../a":[1],"b":[2],"c":[3]},{"a":[1]}):
            with self.assertRaises(ValueError):
                validate_prompts(invalid,512)


class SealedCaptureTests(unittest.TestCase):
    def fixture(self,folder,arm,*,drift=False,changed=False):
        folder.mkdir()
        prompts={"a":[1],"b":[2],"c":[3]}
        envelope={"vocab":12,"max_model_len":256,"max_num_seqs":3,
                  "max_num_batched_tokens":512,"gpu_memory_utilization":.7}
        context={"cell":{"tp":1,"dtype":"float16","arms":["compat","active"]},
                 "model_fingerprint":"b"*64,"host_wheel_sha256":"c"*64,
                 "verified_host":{"wheel_sha256":"c"*64},"policy":POLICY,
                 "prompts":prompts,"observe_schedule":False,"gdn_layers":[],
                 "host_fingerprint":("e" if drift else "d")*64,"envelope":envelope}
        req={}
        for prefix in ("singleton/","batch/","reverse/","repeat/"):
            for name,ids in prompts.items():
                if prefix=="repeat/" and name!="a":
                    continue
                row=list(range(12))
                if changed:
                    row[0]-=2.
                req[prefix+name]={"prompt_ids":ids,"token_ids":[11,11],
                                  "raw_logits":[row,row.copy()]}
        value={"status":"captured","arm":arm,"context_sha256":fingerprint(context),
               "model_fingerprint":context["model_fingerprint"],"vocab":12,
               "config":{"logprobs_mode":"raw_logits","max_logprobs":-1,"enforce_eager":True,
                         "gpu_memory_utilization":.7},
               "resolved_model_dtype":"torch.float16","resolved_envelope":{
                    "max_model_len":256,"max_num_seqs":3,"max_num_batched_tokens":512,
                    "cache_dtype":"float16","tp":1,"enable_prefix_caching":False,
                    "enable_extensible_kv_cache":False},"requests":req,"schedule":{}}
        baseline={"0000:01:00.0":{"total_bytes":32*1024**3,"used_bytes":0}}
        save_json(folder/"result.json",value)
        save_json(folder/"release.json",{"status":"passed","stable_samples":3,
                  "baseline":baseline,"last":baseline})
        save_json(folder/"ipc.json",{"worker_exit_code":0,"idle_after":"passed"})
        (folder/"worker.log").write_text("fixture")
        path=folder/"capture.json"
        save_json(path,{"schema":2,"arm":arm,"context":context,"context_sha256":fingerprint(context),
            "files":{n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in
                     ("result.json","release.json","worker.log","ipc.json")}})
        return path,hashlib.sha256(path.read_bytes()).hexdigest()

    def test_independent_pair_and_unchanged_numerical_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root/"a","compat")
            b=self.fixture(root/"b","active")
            c=self.fixture(root/"c","active",changed=True)
            result=compare_receipts(*a,*b)
            self.assertEqual(result["status"],"bounded-eager-full-logit-pair-passed")
            self.assertEqual(result["actual_schedule"]["active"]["actual_batching"],"manual-review-required")
            self.assertEqual(compare_receipts(*a,*c)["status"],"failed")

    def test_mismatched_host_or_tampered_capture_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root/"a","compat")
            b=self.fixture(root/"b","active",drift=True)
            with self.assertRaisesRegex(ValueError,"contexts differ"):
                compare_receipts(*a,*b)
            (b[0].parent/"release.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                compare_receipts(*a,*b)

    def test_targeted_metrics_report_non_generated_token(self):
        a={"singleton/a":{"raw_logits":[[4.,2.,1.]]}}
        b={"singleton/a":{"raw_logits":[[4.,0.,3.]]}}
        row=targeted_metrics(a,b,{"a":{"token_id":1}})["singleton/a"]
        self.assertEqual(row["reference_rank"],2)
        self.assertEqual(row["active_rank"],3)
        self.assertGreater(row["abs_delta_nats"],2.)


if __name__=="__main__":
    unittest.main()
