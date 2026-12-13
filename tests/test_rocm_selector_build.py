# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_rocm_selector_build as m


class SelectorBuildTests(unittest.TestCase):
    def test_container_isolation_arguments(self):
        with patch.object(m.os,"getuid",return_value=1001),patch.object(m.os,"getgid",return_value=1001):
            command=m.command(["docker"],Path("/inputs-test"),Path("/work-test"))
        for arg in ("--network=none","--read-only","--user=1001:1001",
                    "--cap-drop=ALL","--security-opt=no-new-privileges",
                    "--env=ROCM_SDK_TARGET_FAMILY=gfx1030",
                    "--env=SOURCE_DATE_EPOCH=1700000000"):
            self.assertIn(arg,command)
        self.assertNotIn("--privileged",command)
        self.assertFalse(any(arg.startswith("--device") for arg in command))
        self.assertIn(m.IMAGE,command)
        with patch.object(m.os,"getuid",return_value=0),self.assertRaises(ValueError):
            m.command(["docker"],Path("/inputs-test"),Path("/work-test"))


if __name__=="__main__":
    unittest.main()
