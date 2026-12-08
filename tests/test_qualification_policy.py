# SPDX-License-Identifier: GPL-3.0-only
"""Sealed QR route receipts; no simulated receipt qualifies physical hardware."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from qualification_policy import QR_MARKER, qr_route_evidence, qr_controls


class QRQualificationPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log=Path(tmp.name)/"worker.log"
        self.cell={"tp":2,"dtype":"float16","graphs":False,"profile":"qualification",
                   "arms":["compat","active","qr-reference","qr-peer-link","qr-host-clique"]}

    def rows(self,route="peer-link",event="native-eager"):
        return [dict(group="tp:0",rank=r,world=2,route=route,
                     probes=4 if route=="peer-link" else 0,host_custom_ar=False,
                     event=e,dtype=None if e in ("init","close") else "torch.float16")
                for r in range(2) for e in ("init",event,"close")]

    def write(self,rows):
        self.log.write_text("irrelevant log\n"+"\n".join("worker: "+QR_MARKER+json.dumps(r)
                                                        for r in rows)+"\n")

    def test_matched_controls_and_observed_routes(self):
        for arm,route,event in (("qr-peer-link","peer-link","native-eager"),
                                ("qr-host-clique","host-clique","native-eager"),
                                ("qr-reference","host","host")):
            self.write(self.rows(route,event))
            result=qr_route_evidence(self.log,self.cell,arm)
            self.assertEqual(result["route"],route)
            self.assertTrue(result["close_all_ranks"])
            self.assertEqual(result["graph_replay"],"not-requested")
        self.cell["graphs"]=True
        self.write(self.rows(event="native-capture"))
        self.assertEqual(qr_controls(self.cell,"qr-peer-link")["ALU_QR_SERIALIZED_GRAPH"],"1")
        self.assertEqual(qr_route_evidence(self.log,self.cell,"qr-peer-link")["graph_replay"],
                         "manual-physical-review-required")

    def test_wrong_route_missing_rank_and_capture_fail_closed(self):
        for key,value in (("rank",True),("rank",1),("world",4),("route","host-clique"),
                          ("host_custom_ar",True),("probes",0),("dtype","torch.bfloat16"),
                          ("event","native-capture"),("group","tp:1")):
            rows=self.rows()
            rows[1][key]=value
            self.write(rows)
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                qr_route_evidence(self.log,self.cell,"qr-peer-link")
        for rows in (self.rows()[:3], self.rows()[:1]+self.rows()[2:],
                     self.rows()+self.rows()[:1], self.rows("host","host")):
            self.write(rows)
            with self.assertRaises(ValueError):
                qr_route_evidence(self.log,self.cell,"qr-peer-link")
        self.cell["graphs"]=True
        self.write(self.rows())
        with self.assertRaises(ValueError):
            qr_route_evidence(self.log,self.cell,"qr-peer-link")

    def test_close_missing_is_explicit_limitation_not_replay_claim(self):
        self.write([r for r in self.rows() if r["event"]!="close"])
        result=qr_route_evidence(self.log,self.cell,"qr-peer-link")
        self.assertFalse(result["close_all_ranks"])
        self.assertEqual(result["status"],"submission-observed")

    def test_host_reference_cannot_submit_native(self):
        self.write(self.rows("host","native-eager"))
        with self.assertRaises(ValueError):
            qr_route_evidence(self.log,self.cell,"qr-reference")


if __name__=="__main__":
    unittest.main()
