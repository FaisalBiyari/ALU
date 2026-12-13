# SPDX-License-Identifier: GPL-3.0-only
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import verify_dependency_wheelhouse as m


class DependencyWheelhouseTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.env,self.tags=m.target_environment({"python_full_version":"3.12.16","glibc_minor":39,
                                                  "platform_release":"fixture","platform_version":"fixture"})

    def wheel(self,name,requirements=(),extras=(),tag="py3-none-any",version="1.0",broken=False):
        d=name+"-"+version+".dist-info/"
        p=self.root/(name+"-"+version+"-"+tag+".whl")
        meta="Metadata-Version: 2.4\nName: "+name+"\nVersion: "+version+"\nRequires-Python: >=3.12\n"
        meta+="".join("Requires-Dist: "+r+"\n" for r in requirements)
        meta+="".join("Provides-Extra: "+r+"\n" for r in extras)
        files={d+"METADATA":meta.encode(),d+"WHEEL":("Wheel-Version: 1.0\nTag: "+tag+"\n").encode(),
               d+"licenses/LICENSE":b"fixture",name+".py":b"pass\n"}
        rec=d+"RECORD"
        buf=io.StringIO(newline="")
        csv.writer(buf).writerows([[n,"sha256="+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("="),str(len(b))]
                                   for n,b in files.items()]+[[rec,"",""]])
        files[rec]=buf.getvalue().encode()
        if broken:
            files[name+".py"]=b"changed"
        with zipfile.ZipFile(p,"w") as z:
            for n,b in files.items():
                z.writestr(n,b)
        row={"filename":p.name,"size":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
             "publisher_evidence_sha256":"a"*64}
        return p,row

    def inspect(self,*args,**kwargs):
        p,row=self.wheel(*args,**kwargs)
        return m.inspect_wheel(p,row,self.env,self.tags)

    def test_extra_propagation_and_marker_environment(self):
        rows=[self.inspect("a",['b[gpu]>=1','ignored; sys_platform == "win32"']),
              self.inspect("b",['c==1.0; extra == "gpu"'],["gpu"]),self.inspect("c")]
        roots,edges=m.verify_closure(rows,[m.requirement("a==1.0")],self.env)
        self.assertEqual(roots,["a"])
        self.assertEqual(edges,{"a":["b"],"b":["c"],"c":[]})
        for bad in (rows[:2],rows+[self.inspect("unneeded")]):
            with self.assertRaises(ValueError):
                m.verify_closure(bad,[m.requirement("a")],self.env)
        with self.assertRaisesRegex(ValueError,"unsatisfied"):
            m.verify_closure(rows,[m.requirement("a==2")],self.env)
        with self.assertRaisesRegex(ValueError,"missing requested extra"):
            m.verify_closure(rows,[m.requirement("a[missing]")],self.env)

    def test_lock_preserves_transitive_extras_and_builder_accepts_it(self):
        from build_vllm_host import validate_lock
        rows=[self.inspect("a",["b[gpu]>=1","b[dev]>=1"]),
              self.inspect("b",['c; extra == "gpu"','d; extra == "dev"'],["gpu","dev"]),
              self.inspect("c"),self.inspect("d")]
        roots,edges,extras=m.verify_closure(rows,[m.requirement("a")],self.env,with_extras=True)
        self.assertEqual(extras,{"a":[],"b":["dev","gpu"],"c":[],"d":[]})
        report={"wheels":rows,"selected_extras":extras}
        lock=m.lock_text(report)
        self.assertIn("b[dev,gpu]==1.0 --hash=sha256:",lock)
        self.assertEqual(validate_lock(lock),lock)
        with self.assertRaises(ValueError):
            m.lock_text(dict(report,selected_extras={}))
        with self.assertRaises(ValueError):
            m.lock_text(dict(report,selected_extras=dict(extras,b=["missing"])))

    def test_wheel_hash_record_and_platform(self):
        p,row=self.wheel("a")
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            m.inspect_wheel(p,dict(row,sha256="0"*64),self.env,self.tags)
        with self.assertRaisesRegex(ValueError,"RECORD mismatch"):
            self.inspect("broken",broken=True)
        with self.assertRaisesRegex(ValueError,"incompatible"):
            self.inspect("wrong",tag="cp312-cp312-win_amd64")
        with self.assertRaises(ValueError):
            self.inspect("url",requirements=["b @ https://example.invalid/b.whl"])

    def test_inventory_requires_independent_source_evidence(self):
        p,row=self.wheel("a")
        plan="b"*64
        data={"schema":1,"plan_sha256":plan,"wheels":[row]}
        self.assertEqual(m.validate_inventory(data,plan),[row])
        with self.assertRaises(ValueError):
            m.validate_inventory(data,"c"*64)
        with self.assertRaises(ValueError):
            m.validate_inventory(dict(data,wheels=[row,row]),plan)
        with self.assertRaises(ValueError):
            m.validate_inventory(dict(data,wheels=[dict(row,publisher_evidence_sha256="")]),plan)

    def test_sbom_edges_and_hashes(self):
        a=self.inspect("a",["b"])
        b=self.inspect("b")
        roots,edges=m.verify_closure([a,b],[m.requirement("a")],self.env)
        value=m.sbom({"host_commit":m.HOST_COMMIT,"wheels":[a,b],"root_names":roots,"dependencies":edges})
        self.assertEqual(value["bomFormat"],"CycloneDX")
        self.assertEqual(value["components"][0]["hashes"][0]["content"],a["sha256"])
        self.assertEqual(value["dependencies"][1]["dependsOn"],["pkg:pypi/b@1.0"])

    def test_target_and_source_fail_closed(self):
        with self.assertRaises(ValueError):
            m.target_environment({"python_full_version":"3.13.0","glibc_minor":39,
                                  "platform_release":"","platform_version":""})
        with self.assertRaises(ValueError):
            m.source_inputs(self.root)


if __name__=="__main__":
    unittest.main()
