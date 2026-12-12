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
    def fixture(self,folder,arm,*,drift=False,changed=False,lds=False,
                invariant=False,log="fixture",host_override=None,guard=False,
                release_override=None,ipc_override=None,expected_gpus=None):
        folder.mkdir()
        prompts={"a":[1],"b":[2],"c":[3]}
        envelope={"vocab":12,"max_model_len":256,"max_num_seqs":3,
                  "max_num_batched_tokens":512,"gpu_memory_utilization":.7}
        context={"cell":{"tp":1,"dtype":"float16","arms":["compat","active"]},
                 "model_fingerprint":"b"*64,"host_wheel_sha256":"c"*64,
                 "verified_host":{"wheel_sha256":"c"*64},"policy":POLICY,
                 "prompts":prompts,"observe_schedule":False,"gdn_layers":[],
                 "host_fingerprint":("e" if drift else "d")*64,"envelope":envelope}
        if lds or guard:
            from lds_host import VARIANT
            from rocm_host import GUARD_VARIANT
            context.update(lds_dtype="float16" if lds else None, rocm_host_compat=guard)
            context["verified_host"].update(
                variant=VARIANT if lds else GUARD_VARIANT,
                lds_dtype="float16" if lds else None,import_origin_verified=True)
            if lds:
                context["cell"].update(tp=2,lds_head_sizes=[128] if invariant else [256,512])
                if invariant:
                    context["cell"]["arms"] += ["invariant-compat","invariant-active"]
        if host_override:
            context["verified_host"].update(host_override)
        if expected_gpus is not None:
            context["expected_gpus"]=expected_gpus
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
                    "cache_dtype":"float16","tp":context["cell"]["tp"],"enable_prefix_caching":False,
                    "enable_extensible_kv_cache":False},"requests":req,"schedule":{}}
        baseline={f"0000:{i+1:02x}:00.0":{"total_bytes":32*1024**3,"used_bytes":0}
                  for i in range(expected_gpus or context["cell"]["tp"])}
        save_json(folder/"result.json",value)
        save_json(folder/"release.json",dict({"status":"passed","stable_samples":3,
                  "baseline":baseline,"last":baseline},**(release_override or {})))
        save_json(folder/"ipc.json",dict({"worker_exit_code":0,"idle_after":"passed"},
                  **(ipc_override or {})))
        (folder/"worker.log").write_text(log)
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

    def test_sealed_capture_rejects_impossible_cleanup_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            good=self.fixture(root/"good","compat")
            invalid={"0000:01:00.0":{"total_bytes":32*1024**3,"used_bytes":-1}}
            for i, override in enumerate(({"baseline":{},"last":{}},
                                         {"baseline":invalid,"last":invalid},
                                         {"stable_samples":3.0},
                                         {"stable_samples":2},
                                         {"tolerance_bytes":1024**3})):
                bad=self.fixture(root/f"bad-{i}","active",release_override=override)
                with self.subTest(override=override), self.assertRaises(ValueError):
                    compare_receipts(*good,*bad)
            bad=self.fixture(root/"bad-exit","active",ipc_override={"worker_exit_code":False})
            with self.assertRaises(ValueError):
                compare_receipts(*good,*bad)

    def test_sealed_capture_enforces_reserved_gpu_count_and_historical_tp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root/"a","compat",expected_gpus=4)
            b=self.fixture(root/"b","active",expected_gpus=4)
            self.assertEqual(compare_receipts(*a,*b)["status"],"bounded-eager-full-logit-pair-passed")
            one={"0000:01:00.0":{"total_bytes":32*1024**3,"used_bytes":0}}
            bad=self.fixture(root/"bad","active",expected_gpus=4,
                             release_override={"baseline":one,"last":one})
            with self.assertRaisesRegex(ValueError,"inventory differs"):
                compare_receipts(*a,*bad)
            c=self.fixture(root/"lds-a","compat",lds=True,log=self.lds_log())
            d=self.fixture(root/"lds-b","active",lds=True,log=self.lds_log(),
                           release_override={"baseline":one,"last":one})
            with self.assertRaisesRegex(ValueError,"inventory differs"):
                compare_receipts(*c,*d)

    def lds_log(self, *, invariant=False, gemm=True):
        heads = (128,) if invariant else (256,512)
        rows = [f"ALU_LDS_ROUTE dtype=float16 rank={rank} device=cuda:{rank} D={head} "
                f"mode=2d tile=16 stages=1 invariant={int(invariant)}"
                for rank in range(2) for head in heads]
        if invariant and gemm:
            rows += [f"ALU_INVARIANT_GEMM_LDS rank={rank} kind=mm dtype=float16 "
                     "bm=32 bn=64 bk=32 warps=4 stages=1" for rank in range(2)]
        return "\n".join(rows)+"\n"

    def test_independent_lds_receipts_recheck_all_rank_head_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            log=self.lds_log()
            a=self.fixture(root/"a","compat",lds=True,log=log)
            b=self.fixture(root/"b","active",lds=True,log=log)
            result=compare_receipts(*a,*b)
            self.assertEqual(result["status"],"bounded-eager-full-logit-pair-passed")
            for role in ("reference","active"):
                evidence=result["actual_schedule"][role]["lds_launch_policy_evidence"]
                self.assertEqual({(r["rank"],r["head_size"]) for r in evidence},
                                 {(rank,head) for rank in range(2) for head in (256,512)})
            for i, bad in enumerate(("missing launch", "\n".join(log.splitlines()[:-1]),
                                     log.replace("dtype=float16","dtype=bfloat16"),
                                     log.replace("rank=1","rank=2"))):
                c=self.fixture(root/f"bad-{i}","active",lds=True,log=bad)
                with self.subTest(log=bad), self.assertRaises(ValueError):
                    compare_receipts(*a,*c)

    def test_independent_invariant_receipts_require_fixed_gemm_every_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            log=self.lds_log(invariant=True)
            a=self.fixture(root/"a","invariant-compat",lds=True,invariant=True,log=log)
            b=self.fixture(root/"b","invariant-active",lds=True,invariant=True,log=log)
            result=compare_receipts(*a,*b)
            self.assertEqual(result["status"],"bounded-eager-full-logit-pair-passed")
            self.assertEqual(len(result["actual_schedule"]["active"]["invariant_gemm_evidence"]),2)
            for i,bad in enumerate((self.lds_log(invariant=True,gemm=False),
                                    "\n".join(log.splitlines()[:-1]),
                                    log.replace("bm=32","bm=64"))):
                c=self.fixture(root/f"bad-{i}","invariant-active",lds=True,invariant=True,log=bad)
                with self.subTest(log=bad), self.assertRaises(ValueError):
                    compare_receipts(*a,*c)

    def test_receipt_cannot_claim_lds_without_verified_host_identity(self):
        from lds_host import VARIANT
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i, override in enumerate(({"variant":"pinned-stock-preimages"},
                                          {"import_origin_verified":False},
                                          {"lds_dtype":"bfloat16"})):
                a=self.fixture(root/f"a-{i}","compat",lds=True,log=self.lds_log(),host_override=override)
                b=self.fixture(root/f"b-{i}","active",lds=True,log=self.lds_log(),host_override=override)
                with self.subTest(override=override), self.assertRaises(ValueError):
                    compare_receipts(*a,*b)
            a=self.fixture(root/"wrong-a","compat",host_override={"variant":VARIANT})
            b=self.fixture(root/"wrong-b","active",host_override={"variant":VARIANT})
            with self.assertRaisesRegex(ValueError,"variant differs"):
                compare_receipts(*a,*b)

    def test_guard_receipts_require_import_identity_not_lds_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=self.fixture(root/"a","compat",guard=True)
            b=self.fixture(root/"b","active",guard=True)
            result=compare_receipts(*a,*b)
            self.assertEqual(result["status"],"bounded-eager-full-logit-pair-passed")
            self.assertNotIn("lds_launch_policy_evidence",result["actual_schedule"]["active"])
            for i,override in enumerate(({"import_origin_verified":False},{"lds_dtype":"float16"})):
                a=self.fixture(root/f"bad-a-{i}","compat",guard=True,host_override=override)
                b=self.fixture(root/f"bad-b-{i}","active",guard=True,host_override=override)
                with self.assertRaisesRegex(ValueError,"guard-only capture identity"):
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
