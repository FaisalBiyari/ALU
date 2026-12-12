# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from make_logit_prefixes import make_prefixes, source_prefixes, request_origins
from qualification_evidence import read_evidence_json, validate_target_metadata
from run_serving_matrix import ARMS, CORPUS, SEED, model_fingerprint
from model_numerics import POLICY


class TargetPrefixTests(unittest.TestCase):
    def fixture(self):
        ref={"short":{"prompt_token_ids":[1,2,3,4,5],"prompt_logprobs":[-1.,-2.,-3.,-4.]},
             "math":{"prompt_token_ids":[9,8,7,6],"prompt_logprobs":[-1.,-2.,-3.]}}
        act={"short":{"prompt_token_ids":[1,2,3,4,5],"prompt_logprobs":[-1.,-10.05,-3.,-4.]},
             "math":{"prompt_token_ids":[9,8,7,6],"prompt_logprobs":[-5.,-2.,-5.]}}
        return ref,act

    def test_preserve_exact_teacher_forced_position(self):
        a,b=self.fixture()
        prompts,targets=make_prefixes(a,b)
        self.assertEqual(prompts["tail-01"],[1,2])
        self.assertEqual(targets["tail-01"]["token_id"],3)
        self.assertEqual(targets["tail-01"]["position"],2)
        self.assertAlmostEqual(targets["tail-01"]["abs_delta_nats"],8.05)

    def test_explicit_positions_and_mismatched_source(self):
        a,b=self.fixture()
        prompts,targets=make_prefixes(a,b,positions=["short@1","short@2","math@3"])
        self.assertEqual({tuple(x) for x in prompts.values()},{(1,),(1,2),(9,8,7)})
        with self.assertRaises(ValueError):
            make_prefixes(a,b,positions=["short@0","short@2","math@3"])
        b["math"]["prompt_token_ids"][0]=99
        with self.assertRaises(ValueError):
            make_prefixes(a,b)

    def test_candidate_ids_and_logprob_types_are_validated(self):
        for invalid in (True, 1.0):
            a,b=self.fixture()
            b["short"]["prompt_token_ids"][0]=invalid
            with self.assertRaises(ValueError):
                make_prefixes(a,b)
        for invalid in (1.0, float("inf"), float("nan"), True):
            a,b=self.fixture()
            b["short"]["prompt_logprobs"][0]=invalid
            with self.assertRaises(ValueError):
                make_prefixes(a,b)

    def test_explicit_selection_is_ordered_and_can_use_partial_matched_requests(self):
        a,b=self.fixture()
        del b["math"]
        prompts,targets=make_prefixes(a,b,positions=["short@3","short@1","short@2"])
        self.assertEqual(list(prompts.values()),[[1,2,3],[1],[1,2]])
        self.assertEqual(list(t["position"] for t in targets.values()),[3,1,2])
        with self.assertRaises(ValueError):
            make_prefixes(a,b)

    def test_budget_does_not_truncate(self):
        a={"x":{"prompt_token_ids":list(range(80)),"prompt_logprobs":[-1.]*79}}
        b={"x":{"prompt_token_ids":list(range(80)),"prompt_logprobs":[-1.]*76+[-4.,-5.,-6.]}}
        with self.assertRaisesRegex(ValueError,"no truncation"):
            make_prefixes(a,b,max_tokens=32)


class SourceEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.plan_path=self.root/"plan.json"
        self.matrix_path=self.root/"matrix.json"
        self.cell={"id":"S01","model":"q","tp":2,"graphs":False,"profile":"qualification",
                   "max_len":512,"max_seqs":3,"mbt":512,"gmu":.8,"arms":["compat","active"]}
        self.model={"path":str(self.root/"model"),"files":{"config.json":"a"*64,
                    "model.safetensors":"b"*64},"int4":False,"language_model_only":False}
        self.plan_sha=self.write(self.plan_path,{"schema":1,"models":{"q":self.model},"cells":[self.cell]})
        self.prompts={n:[i*10+1,i*10+2,i*10+3,i*10+4] for i,n in enumerate(CORPUS)}
        self.matrix={"schema":1,"status":"failed","seed":SEED,"commit":"c"*40,
                     "plan_sha256":self.plan_sha,"numerical_policy":POLICY,
                     "selected_cells":["S01"],"models":{"q":{"fingerprint":model_fingerprint(self.model)}},
                     "cells":{"S01":{"status":"failed","requested_dtype":"float16",
                       "prompt_lengths":{n:len(ids) for n,ids in self.prompts.items()},"arms":{}}}}
        self.cell_report=self.matrix["cells"]["S01"]
        self.rows={}
        for arm in ("compat","active"):
            requests={n:{"prompt_token_ids":ids.copy(),"prompt_logprobs":[-1.,-2.,-3.]}
                      for n,origin in request_origins().items() for ids in [self.prompts[origin]]}
            if arm=="active":
                requests["short"]["prompt_logprobs"][1]=-10.
            row={"status":"failed" if arm=="active" else "api-regression-passed",
                 "startup":"passed","teardown":"passed","requested_model_dtype":"float16",
                 "requested_cache_dtype":"float16","route_request":ARMS[arm],"requests":requests}
            self.rows[arm]=row
            self.cell_report["arms"][arm]={"status":row["status"],"evidence":f"S01/{arm}/result.json"}

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=json.dumps(value).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def extract(self,*,self_concurrent=False,positions=None,seal=False,wrong_hash=False):
        hashes={}
        for arm,row in self.rows.items():
            hashes[arm]=self.write(self.root/"S01"/arm/"result.json",row)
            if seal:
                self.cell_report["arms"][arm]["result_sha256"]=hashes[arm]
        if seal:
            self.cell_report["prompt_ids_sha256"]=self.write(self.root/"S01"/"prompt_ids.json",self.prompts)
        matrix_sha=self.write(self.matrix_path,self.matrix)
        active="compat" if self_concurrent else "active"
        active_sha=hashes[active] if not wrong_hash else "0"*64
        return source_prefixes(self.matrix_path,matrix_sha,self.plan_path,self.plan_sha,"S01",
                               "compat",active,hashes["compat"],active_sha,
                               positions=positions,self_concurrent=self_concurrent)

    def test_historical_failed_numeric_arm_and_new_sealed_inputs(self):
        for seal in (False,True):
            with self.subTest(seal=seal):
                result=self.extract(seal=seal)
                self.assertEqual(result["prompts"]["tail-01"],self.prompts["short"][:2])
                self.assertEqual(result["targets"]["tail-01"]["token_id"],self.prompts["short"][2])
                self.assertEqual(result["targets"]["tail-01"]["abs_delta_nats"],8.)

    def test_matrix_and_arm_provenance_mismatch_rejected(self):
        self.matrix["numerical_policy"]={"id":"relaxed"}
        with self.assertRaises(ValueError):
            self.extract()
        self.matrix["numerical_policy"]=POLICY
        self.rows["active"]["requested_model_dtype"]="bfloat16"
        with self.assertRaises(ValueError):
            self.extract()
        self.rows["active"]["requested_model_dtype"]="float16"
        self.cell_report["arms"]["active"]["result_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"arm digest differs"):
            self.extract()

    def test_new_sealed_prompt_history_and_legacy_repeat_mismatch_rejected(self):
        self.rows["active"]["requests"]["short"]["prompt_token_ids"][-1]=999
        with self.assertRaises(ValueError):
            self.extract(seal=True)
        del self.cell_report["prompt_ids_sha256"]
        for step in self.cell_report["arms"].values():
            del step["result_sha256"]
        with self.assertRaisesRegex(ValueError,"repeated prompt history"):
            self.extract()

    def test_partial_evidence_needs_explicit_positions_and_same_arm_hash(self):
        del self.rows["active"]["requests"]["long"]
        with self.assertRaisesRegex(ValueError,"incomplete automatic"):
            self.extract()
        data=self.extract(positions=["short@1","short@2","short@3"])
        self.assertEqual(len(data["prompts"]),3)
        data=self.extract(self_concurrent=True)
        self.assertEqual(data["source"]["reference_sha256"],data["source"]["active_sha256"])
        with self.assertRaisesRegex(ValueError,"comparison arms"):
            self.extract(self_concurrent=True,wrong_hash=True)

    def test_target_metadata_cannot_relabel_positions_or_source(self):
        data=self.extract()
        validate_target_metadata(data["prompts"],data["targets"],data["source"],ARMS)
        for field,value in (("position",99),("token_id",True),("abs_delta_nats",0.0),
                            ("candidate_request","other"),("reference_logprob",1.0)):
            targets=copy.deepcopy(data["targets"])
            targets["tail-01"][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_target_metadata(data["prompts"],targets,data["source"],ARMS)
        with self.assertRaises(ValueError):
            validate_target_metadata(data["prompts"],data["targets"],None,ARMS)
        with self.assertRaises(ValueError):
            validate_target_metadata(data["prompts"],data["targets"],
                                     dict(data["source"],commit="unknown"),ARMS)


class BoundedEvidenceTests(unittest.TestCase):
    def test_verified_bytes_and_ambiguous_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"evidence.json"
            for raw in (b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":1e999}'):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_evidence_json(path,100,sha256=hashlib.sha256(raw).hexdigest())
            raw=b'{"x":1}'
            path.write_bytes(raw)
            sha=hashlib.sha256(raw).hexdigest()
            self.assertEqual(read_evidence_json(path,100,sha256=sha),{"x":1})
            for limit,expected in ((2,sha),(100,"0"*64)):
                with self.assertRaises(ValueError):
                    read_evidence_json(path,limit,sha256=expected)

    def test_symlink_and_fifo_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            target=root/"target"
            target.write_text("{}")
            link=root/"link"
            link.symlink_to(target)
            fifo=root/"fifo"
            os.mkfifo(fifo)
            for path in (link,fifo):
                with self.assertRaises(ValueError):
                    read_evidence_json(path,100)


if __name__=="__main__":
    unittest.main()
