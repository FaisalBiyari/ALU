# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests of C16.4 numerical gates (no model or GPU required)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_numerics import delta_metrics, full_logit_metrics, logprob_gate, ranked_tail


class ModelNumericsTests(unittest.TestCase):
    def test_rare_qwen_tail_cannot_hide_in_mean(self):
        a = [-2.] * 5404
        for tail in (2.05, 2.51):
            b = a.copy()
            b[541] -= tail
            metrics = delta_metrics(a,b)
            self.assertLess(metrics["mean_abs"], .01)
            self.assertEqual(metrics["above_0_5"], 1)
            self.assertEqual(logprob_gate(metrics, delta_metrics(a,a), [])["status"], "failed")

    def test_accept_finite_bounded_identical_and_reject_divergence(self):
        metrics = delta_metrics([-1.,-2.],[-1.001,-2.001])
        self.assertEqual(logprob_gate(metrics, metrics, [])["status"], "passed")
        self.assertEqual(logprob_gate(metrics, metrics, [], strict=True)["status"], "failed")
        self.assertEqual(logprob_gate(metrics, metrics, ["different"])["status"], "failed")
        self.assertEqual(logprob_gate(metrics, {"count": 0}, [])["status"], "failed")

    def test_full_logits_argmax_and_common_offset(self):
        a = [float(i) for i in range(20)]
        self.assertEqual(full_logit_metrics(a,a,strict=True)["status"], "passed")
        b = [x+1 for x in a]
        result = full_logit_metrics(a,b)
        self.assertEqual(result["normalized_logprobs"]["max_abs"], 0.)
        self.assertEqual(result["status"], "failed")
        b = a.copy()
        b[-2], b[-1] = 19.1, 19.0
        self.assertIn("argmax divergence", full_logit_metrics(a,b)["reasons"])

    def test_tail_diagnostics_do_not_replace_max_gate(self):
        a=[0.]*10000
        b=a.copy()
        b[51]=8.05
        metrics=delta_metrics(a,b)
        self.assertEqual(metrics["p99_9_abs"],0.)
        self.assertEqual(metrics["above_4"],1)
        self.assertEqual(logprob_gate(metrics,delta_metrics(a,a),[])["status"],"failed")
        row=full_logit_metrics([3.,2.,1.],[3.,2.,-4.])
        self.assertEqual(row["top_gap_reference"],1.)
        self.assertEqual(row["worst_normalized_token_deltas"][0]["token_id"],2)
        self.assertEqual(row["status"],"failed")
        self.assertEqual(full_logit_metrics([-0.,1.],[0.,1.],strict=True)["status"],"failed")

    def test_reject_nonfinite_and_incomplete_vectors(self):
        for b in ([], [1.], [float("nan"),2.], [float("inf"),2.], [True,2.]):
            with self.subTest(b=b), self.assertRaises(ValueError):
                full_logit_metrics([1.,2.], b)

    def test_tail_positions_are_teacher_forced(self):
        rows = ranked_tail([-1.,-2.],[-1.1,-4.5],[42,7,99],"request")
        self.assertEqual(rows[0]["position"], 2)
        self.assertEqual(rows[0]["token_id"], 99)
        self.assertEqual(rows[0]["abs_delta_nats"], 2.5)


if __name__ == "__main__":
    unittest.main()
