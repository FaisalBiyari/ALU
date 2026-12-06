# SPDX-License-Identifier: GPL-3.0-only
"""Full-logit evidence contract tests using fake host responses."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_full_logit_qualification import extract_vector, extract_output, compare_output, validate_prompts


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


if __name__=="__main__":
    unittest.main()
