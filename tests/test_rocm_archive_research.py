# SPDX-License-Identifier: GPL-3.0-only
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import research_rocm_archives as m


class ArchiveResearchTests(unittest.TestCase):
    def test_exact_publisher_and_target(self):
        _,tags=m.target_environment(m.TARGET)
        n="torch-2.13.0%2Brocm10.0.0-cp312-cp312-linux_x86_64.whl"
        base=m.FRAMEWORK+"torch/"
        digest="a"*64
        html=lambda link:f'<a href="{link}">wheel</a>'.encode()
        rows=m.parse_index(html(n+"#sha256="+digest),base,"torch",m.PINS["torch"],tags)
        self.assertEqual(rows[0]["index_sha256"],digest)
        self.assertEqual(m.parse_index(html(n.replace("linux_x86_64","win_amd64")),base,
                                       "torch",m.PINS["torch"],tags),[])
        with self.assertRaises(ValueError):
            m.parse_index(html("https://example.invalid/"+n),base,"torch",m.PINS["torch"],tags)

    def test_selector_no_extraction_and_path_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/"rocm-10.0.0.tar.gz"
            def make(extra=None):
                rows={"rocm-10.0.0/PKG-INFO":b"Name: rocm\nVersion: 10.0.0\nProvides-Extra: devel\n",
                      "rocm-10.0.0/pyproject.toml":b'[build-system]\nrequires=["setuptools"]\nbuild-backend="setuptools.build_meta"\n',
                      "rocm-10.0.0/setup.py":b"raise RuntimeError('not executed')\n"}
                if extra:
                    rows[extra]=b"fixture"
                with tarfile.open(p,"w:gz") as archive:
                    for name,raw in rows.items():
                        info=tarfile.TarInfo(name)
                        info.size=len(raw)
                        archive.addfile(info,io.BytesIO(raw))
            make()
            self.assertEqual(m.selector(p)["status"],"SOURCE_INSPECTED_NOT_BUILT")
            self.assertEqual(list(root.iterdir()),[p])
            make("rocm-10.0.0/../escape")
            with self.assertRaises(ValueError):
                m.selector(p)

    def test_root_conflict_and_incomplete_distinguished(self):
        env,_=m.target_environment(m.TARGET)
        rows=[{"name":"torch","version":m.PINS["torch"][0],
               "status":"ARCHIVE_RECORD_VERIFIED",
               "requirements":["triton=="+m.PINS["triton"][1]]},
              {"name":"torchvision","version":m.PINS["torchvision"][0],
               "status":"ARCHIVE_RECORD_VERIFIED","requirements":[]}]
        for name in ("torchaudio","triton"):
            rows.extend({"name":name,"version":v,"status":"ARCHIVE_RECORD_VERIFIED","requirements":[]}
                        for v in m.PINS[name])
        matrix=m.matrix(rows,env)
        self.assertEqual([r["status"] for r in matrix],
                         ["ROOT_CONFLICT","ROOT_EDGES_COMPATIBLE","ROOT_CONFLICT","ROOT_EDGES_COMPATIBLE"])
        self.assertTrue(all(r["status"]=="INCOMPLETE" for r in m.matrix(rows[:1],env)))


if __name__=="__main__":
    unittest.main()
