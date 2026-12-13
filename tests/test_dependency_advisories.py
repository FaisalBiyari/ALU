# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import screen_dependency_advisories as m


class AdvisoryScreenTests(unittest.TestCase):
    def test_page_tokens_and_missing_coverage(self):
        calls=[]
        def request(batch):
            calls.append(batch)
            if len(calls)==1:
                return {"results":[{"vulns":[{"id":"GHSA-fixture"}],"next_page_token":"next"},{}]}
            self.assertEqual(batch[0]["page_token"],"next")
            return {"results":[{"vulns":[{"id":"CVE-fixture"}]}]}
        self.assertEqual(m.screen([("a","1"),("b","2")],request),
                         {("a","1"):["CVE-fixture","GHSA-fixture"],("b","2"):[]})
        with self.assertRaises(ValueError):
            m.screen([("a","1")],lambda q:{"results":[]})
        with self.assertRaises(ValueError):
            m.screen([("a","1")],lambda q:{"results":[{"error":"unknown"}]})

    def test_reject_repeating_page_token(self):
        with self.assertRaises(ValueError):
            m.screen([("a","1")],lambda q:{"results":[{"next_page_token":"same"}]})


if __name__=="__main__":
    unittest.main()
