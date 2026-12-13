# SPDX-License-Identifier: GPL-3.0-only
"""Keep public entry points aligned with actual source and documentation."""
from pathlib import Path
import re
import runpy
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from lds_host import HOST_COMMIT


class PublicDocumentationTests(unittest.TestCase):
    def test_versions_and_host_source_identity(self):
        engine=runpy.run_path(str(ROOT/"wheel/alu_attn/_version.py"))["__version__"]
        addon=runpy.run_path(str(ROOT/"addons/alu_qwen3827/_version.py"))["__version__"]
        for rel in ("README.md","docs/RELEASE_READINESS.md","CHANGELOG.md"):
            text=(ROOT/rel).read_text()
            self.assertIn(engine,text,rel)
            self.assertIn(addon,text,rel)
        for rel in ("README.md","docs/DEPLOYMENT.md","docs/RELEASE_READINESS.md","docs/PERFORMANCE.md"):
            self.assertIn(HOST_COMMIT,(ROOT/rel).read_text(),rel)
        self.assertNotIn("To be added later.",(ROOT/"README.md").read_text())

    def test_public_entry_point_relative_links_exist(self):
        files=["README.md","CHANGELOG.md","SECURITY.md","CONTRIBUTING.md",
               "addons/alu_qwen3827/README.md","docs/RELEASE_READINESS.md",
               "docs/PERFORMANCE.md","docs/DEPLOYMENT.md"]
        for rel in files:
            path=ROOT/rel
            for link in re.findall(r"\[[^\]\n]+\]\(([^)\s]+)\)",path.read_text()):
                if "://" in link or link.startswith("#"):
                    continue
                target=(path.parent/link.split("#",1)[0]).resolve()
                with self.subTest(file=rel,link=link):
                    self.assertTrue(target.is_relative_to(ROOT))
                    self.assertTrue(target.exists())

    def test_current_versioned_launchers_exist(self):
        engine=runpy.run_path(str(ROOT/"wheel/alu_attn/_version.py"))["__version__"]
        for filename in (f"ALU-v{engine}-Install.sh","vLLM-0.34.0-Build.sh",
                         f"vLLM-0.34.0-ALU-v{engine}-Qwen3.8-27B-fp16-serve.sh",
                         f"vLLM-0.34.0-ALU-v{engine}-Qwen3.8-27B-INT4-serve.sh"):
            self.assertTrue((ROOT/"scripts"/filename).is_file(),filename)


if __name__=="__main__":
    unittest.main()
