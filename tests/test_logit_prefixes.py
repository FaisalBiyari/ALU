# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from make_logit_prefixes import make_prefixes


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

    def test_budget_does_not_truncate(self):
        a={"x":{"prompt_token_ids":list(range(80)),"prompt_logprobs":[-1.]*79}}
        b={"x":{"prompt_token_ids":list(range(80)),"prompt_logprobs":[-1.]*76+[-4.,-5.,-6.]}}
        with self.assertRaisesRegex(ValueError,"no truncation"):
            make_prefixes(a,b,max_tokens=32)


if __name__=="__main__":
    unittest.main()
