# SPDX-License-Identifier: GPL-3.0-only
"""The known LDS startup failure must never be reported as equivalence."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_qualification import f06_candidate


class BF16QualificationTests(unittest.TestCase):
    def test_exact_signature_requires_failed_bf16_startup_and_clean_teardown(self):
        cell = {"dtype": "bfloat16"}
        report = {"status": "failed", "startup": "not-ready", "teardown": "passed",
                  "requests": {}, "requested_model_dtype": "bfloat16", "startup_exit_code": 1}
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            msg = "triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 81920, Hardware limit: 65536"
            log.write_text(msg)
            result = f06_candidate(cell, report, log)
            self.assertEqual(result["equivalence"], "not-tested")
            self.assertIsNone(f06_candidate({"dtype": "float16"}, report, log))
            for key, bad in (("status","api-regression-passed"),("startup","passed"),
                             ("teardown","failed"),("startup_exit_code",-9),
                             ("startup_exit_code",0),("requested_model_dtype","float16"),
                             ("requests",{"short": {}})):
                self.assertIsNone(f06_candidate(cell, dict(report, **{key:bad}), log))
            for text in (msg.replace("81920", "98304"),msg+"\\nHIP error: illegal memory access",
                         "unrelated timeout",msg.replace("triton.", "other.")):
                log.write_text(text)
                self.assertIsNone(f06_candidate(cell, report, log))


if __name__ == "__main__":
    unittest.main()
