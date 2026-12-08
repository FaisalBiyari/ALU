# SPDX-License-Identifier: GPL-3.0-only
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from capture_probe import schedule_rows,validate_schedule
from logit_memory import fingerprint


class ScheduleProbeTests(unittest.TestCase):
    def fixture(self):
        expected={"a":[10,11],"b":[12],"c":[13,14]}
        prefill={"req_ids":["B","A","C"],"counts":[1,2,2],"starts":[0,0,0],
                 "prefilling":[True]*3,"tokens":[12,10,11,13,14],"positions":[0,0,1,0,1]}
        decode={"req_ids":["C","B","A"],"counts":[1,1,1],"starts":[2,1,2],
                "prefilling":[False]*3,"tokens":[23,22,21],"positions":[2,1,2]}
        outputs={"a":{"token_ids":[21,31]},"b":{"token_ids":[22,32]},"c":{"token_ids":[23,33]}}
        return expected,prefill,decode,outputs

    def test_actual_order_and_history_alignment(self):
        expected,prefill,decode,outputs=self.fixture()
        history={}
        rows=[schedule_rows(batch,expected,history) for batch in (prefill,decode)]
        self.assertEqual([x["name"] for x in rows[0]],["b","a","c"])
        self.assertEqual([x["name"] for x in rows[1]],["c","b","a"])
        self.assertEqual(rows[1][0]["prefix_sha256"],fingerprint([13,14,23]))
        evidence=[{"rank":r,"label":"batch","batches":rows} for r in range(2)]
        self.assertEqual(validate_schedule(evidence,"batch",expected,outputs,2),evidence)
        for invalid in (evidence[:1], [dict(evidence[0],rank=1),evidence[1]]):
            with self.assertRaises(ValueError):
                validate_schedule(invalid,"batch",expected,outputs,2)
        changed=copy.deepcopy(evidence)
        changed[1]["batches"][1][0]["prefix_ids"][-1]=99
        with self.assertRaises(ValueError):
            validate_schedule(changed,"batch",expected,outputs,2)

    def test_chunked_or_misaligned_schedule_fails(self):
        expected,prefill,decode,_=self.fixture()
        for changes in ({"req_ids":["B","A"]},{"positions":[0,0,2,0,1]},
                        {"tokens":[12,10,99,13,14]},{"starts":[1,0,0]},
                        {"prefilling":[False,True,True]}):
            with self.assertRaises(ValueError):
                schedule_rows(dict(prefill,**changes),expected,{})
        history={}
        schedule_rows(prefill,expected,history)
        with self.assertRaises(ValueError):
            schedule_rows(dict(decode,starts=[1,1,2]),expected,history)


if __name__=="__main__":
    unittest.main()
