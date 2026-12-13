# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import review_rocm_selector as m


class SelectorReviewTests(unittest.TestCase):
    def generated(self):
        return (b"# public template\n__version__ = '10.0.0'\n"
                b"PY_PACKAGE_SUFFIX_NONCE = ''\n"
                +m.LIBRARIES_LINE.encode()+b"\n"
                b"DEFAULT_TARGET_FAMILY = 'gfx1010'\n"
                b"AVAILABLE_TARGET_FAMILIES.append('gfx1010')\n"
                b"AVAILABLE_TARGET_FAMILIES.append('gfx1030')\n"
                b"LINUX_TARGET_FAMILIES.append('gfx1030')\n"
                b"WINDOWS_TARGET_FAMILIES.append('gfx1010')\n"
                b"THIS_TARGET_FAMILY = None\n"
                b"THIS_PACKAGE_ENTRY = ALL_PACKAGES['meta']\n")

    def test_generated_literal_trailer_and_scope(self):
        raw=self.generated()
        prefix,result=m.generated(raw)
        self.assertEqual(prefix,b"# public template\n")
        self.assertEqual(result["template_git_blob"],m.git_blob(prefix))
        for bad in (raw+b"import os\n",
                    raw.replace(b"'gfx1030'",b"'gfx90a'"),
                    raw.replace(b"'10.0.0'",b"'10.1.0'"),
                    raw.replace(b"PY_PACKAGE_SUFFIX_NONCE = ''",b"PY_PACKAGE_SUFFIX_NONCE = open('fixture')")):
            with self.assertRaises((ValueError,SyntaxError)):
                m.generated(bad)


if __name__=="__main__":
    unittest.main()
