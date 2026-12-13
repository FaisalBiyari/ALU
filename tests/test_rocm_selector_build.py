# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_rocm_selector_build as m


class SelectorBuildTests(unittest.TestCase):
    def test_container_isolation_arguments(self):
        command=m.command(["docker"],Path("/inputs-test"),Path("/work-test"))
        for arg in ("--network=none","--read-only","--user=65532:65532",
                    "--cap-drop=ALL","--security-opt=no-new-privileges",
                    "--env=ROCM_SDK_TARGET_FAMILY=gfx1030",
                    "--env=SOURCE_DATE_EPOCH=1700000000"):
            self.assertIn(arg,command)
        self.assertNotIn("--privileged",command)
        self.assertFalse(any(arg.startswith("--device") for arg in command))
        self.assertIn(m.IMAGE,command)


if __name__=="__main__":
    unittest.main()
