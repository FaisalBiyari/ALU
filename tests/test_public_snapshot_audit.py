# SPDX-License-Identifier: GPL-3.0-only
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import audit_public_snapshot as audit


class PublicAuditTests(unittest.TestCase):
    def test_approved_metadata_and_substitution(self):
        m=audit.validate_manifest(json.loads((ROOT/"ci/historical-release-inventory.json").read_text()))
        rows=[dict(r,digest="sha256:"+r["sha256"]) for r in m["assets"]]
        release={"id":m["release_id"],"tag_name":m["tag"],"draft":False,"assets":rows}
        audit.verify_metadata(m,release)
        rows[0]["digest"]="sha256:"+"0"*64
        with self.assertRaises(ValueError):
            audit.verify_metadata(m,release)

    def test_url_and_ref_policy(self):
        audit.checked_url("https://release-assets.githubusercontent.com/path")
        for url in ("http://github.com/a","https://github.com.evil.test/a",
                    "https://user@github.com/a","https://github.com:123/a"):
            with self.assertRaises(ValueError):
                audit.checked_url(url)
        raw=b"a"*40+b"\trefs/heads/main\n"
        self.assertEqual(len(audit.refs(raw)),1)
        with self.assertRaises(ValueError):
            audit.refs(raw+raw)

    def test_classification_does_not_publish_locations(self):
        a="a"*40
        b="b"*40
        out="\n".join([f"REVIEW git:{a} rule=private-ipv4 matches=2",
                       f"REVIEW git:{b}/entry-1 rule=sensitive-filename matches=1",
                       "REVIEW git-ref-1 rule=non-noreply-email matches=1",
                       "REVIEW asset-sha256:"+"c"*64+" rule=github-token matches=1"])
        result=audit.classify_review_records(out,4,{a})
        self.assertEqual(result["privacy_records_by_scope"],{
            "current_tree":1,"history_or_other_ref":1,"ref_name":1,"historical_asset":1})
        self.assertEqual(result["privacy_records_by_rule"]["github-token"],1)
        self.assertNotIn(a,json.dumps(result))
        self.assertNotIn(b,json.dumps(result))
        with self.assertRaises(ValueError):
            audit.classify_review_records(out,3,{a})

    def wheel(self, changed=False, missing=False, unsafe=False):
        p="fixture-1.dist-info/"
        files={p+"METADATA":b"Name: fixture\nVersion: 1\n",p+"WHEEL":b"Wheel-Version: 1.0\n",
               p+"licenses/LICENSE":b"fixture","fixture.py":b"pass\n"}
        record=p+"RECORD"
        rows=[[n,"sha256="+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("="),str(len(b))]
              for n,b in files.items()]
        if missing:
            rows.pop()
        buf=io.StringIO(newline="")
        csv.writer(buf).writerows(rows+[[record,"",""]])
        files[record]=buf.getvalue().encode()
        if changed:
            files["fixture.py"]=b"modified"
        if unsafe:
            files["../escape"]=b"fixture"
        data=io.BytesIO()
        with zipfile.ZipFile(data,"w") as z:
            for n,b in files.items():
                z.writestr(n,b)
        return data.getvalue()

    def test_wheel_record_and_paths(self):
        self.assertTrue(audit.wheel_review(self.wheel())["license_present"])
        for mode in ("changed","missing","unsafe"):
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                audit.wheel_review(self.wheel(**{mode:True}))


if __name__=="__main__":
    unittest.main()
