# SPDX-License-Identifier: GPL-3.0-only
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_rocm_sdk_archives as m


class SdkArchiveResearchTests(unittest.TestCase):
    def test_frozen_supplemental_inventory(self):
        value=json.loads((m.ROOT/"ci/rocm100-research-observations.json").read_text())
        self.assertEqual(len(m.approved_rows(value)),9)
        changed=copy.deepcopy(value)
        changed["supplemental_index_rows"][0]["version"]="10.1.0"
        with self.assertRaises(ValueError):
            m.approved_rows(changed)
        changed=copy.deepcopy(value)
        changed["supplemental_index_rows"].pop()
        with self.assertRaises(ValueError):
            m.approved_rows(changed)


if __name__=="__main__":
    unittest.main()
