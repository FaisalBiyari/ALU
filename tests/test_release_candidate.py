# SPDX-License-Identifier: GPL-3.0-only
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import verify_release_candidate as m


class ReleaseCandidateTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def manifest(self):
        roles=m.ROLES|{m.HOST_ROLES["stock"],m.HOST_RECEIPT_ROLES["stock"]}
        files={}
        bundle=self.root/"bundle"
        bundle.mkdir(exist_ok=True)
        for role in sorted(roles):
            name=role+(".whl" if role.endswith("-wheel") else ".json")
            raw=role.encode()
            (bundle/name).write_bytes(raw)
            files[role]={"path":name,"size":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
        return {"schema":1,"purpose":"candidate-evidence-review","source_commit":"a"*40,
                "source_tree":"b"*40,"host_commit":m.HOST_COMMIT,"engine_version":"0.14.0a1",
                "addon_version":"0.10.0a1",
                "scope":{"gpu_arch":"gfx1030","dtype":"float16","experimental_pcie":False,
                         "host_variants":["stock"],"matrix_sha256":files["scope-plan"]["sha256"]},
                "gates":{g:"reviewed-pass" for g in m.GATES},"files":files}

    def test_bundle_inventory_hashes_and_pending_gate(self):
        v=m.validate_manifest(self.manifest())
        bundle=self.root/"bundle"
        self.assertEqual(set(m.verify_bundle(bundle,v)),set(v["files"]))
        (bundle/"unknown").write_text("not approved")
        with self.assertRaisesRegex(ValueError,"inventory"):
            m.verify_bundle(bundle,v)
        (bundle/"unknown").unlink()
        (bundle/v["files"]["engine-wheel"]["path"]).write_text("tampered")
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            m.verify_bundle(bundle,v)
        v["gates"]["model-numerics"]="pending"
        with self.assertRaisesRegex(ValueError,"gate review incomplete"):
            m.validate_manifest(v)

    def test_scope_and_roles_are_fail_closed(self):
        v=self.manifest()
        v["scope"]["experimental_pcie"]=True
        with self.assertRaises(ValueError):
            m.validate_manifest(v)
        v=self.manifest()
        v["scope"]["host_variants"]=["guard","stock"]
        with self.assertRaisesRegex(ValueError,"file roles"):
            m.validate_manifest(v)
        v=self.manifest()
        v["files"]["scope-plan"]["path"]="../scope-plan.json"
        with self.assertRaises(ValueError):
            m.validate_manifest(v)

    def test_exact_host_receipt_scope_and_version_policy(self):
        source=Path(__file__).resolve().parents[1]
        lock_sha="a"*64
        wheel_sha="b"*64
        stack={"torch":"2.13.0+rocm10.0.0","triton":"3.8.0+git669b31ac.rocm10.0.0"}
        observed={"torch_version":stack["torch"],"torch_distribution_version":stack["torch"],
                  "triton_version":"3.8.0","triton_distribution_version":stack["triton"],
                  "hip_version":"7.15.26333","cuda_version":None,
                  "rocm_core_versions":{"devel":"10.0.0","core":"10.0.0"}}
        for variant,kind in (("stock","pinned-stock-preimages"),("guard",m.GUARD_VARIANT),
                             ("lds-fp16",m.LDS_VARIANT)):
            with self.subTest(variant=variant):
                version="0.34.0+rocm100" if variant=="stock" else "0.34.0+g62d4bc3c7.rocm100"
                path=self.root/("vllm-"+version+"-cp312-cp312-linux_x86_64.whl")
                identity={"variant":kind,"host_commit":m.HOST_COMMIT,"host_version":version,
                          "modules":{m.LDS_MODULE:{"patched_sha256":"c"*64}}}
                receipt=dict(identity,schema=1,source_tree=m.HOST_TREE,gpu_arch="gfx1030",
                    builder_sha256=hashlib.sha256((source/"scripts/build_vllm_host.py").read_bytes()).hexdigest(),
                    dependency_lock_sha256=lock_sha,wheel=path.name,wheel_sha256=wheel_sha,
                    requested_dtype="float16" if variant=="lds-fp16" else None,
                    available_dtypes=["float16","bfloat16"] if variant=="lds-fp16" else [],
                    status="build-only; physical-qualification-required",
                    version_policy={"method":"upstream-scm-v1" if variant=="stock" else "pinned-upstream-override-v1",
                                    "expected_version":version,"host_commit":m.HOST_COMMIT,
                                    "target_device":"rocm","stack":observed})
                if variant=="lds-fp16":
                    receipt.update(candidate_sha256="c"*64,source_sha256=m.SOURCE_SHA256,
                                   source_blob=m.SOURCE_BLOB,module=m.LDS_MODULE)
                def verify(value):
                    m.verify_host_receipt(value,identity,variant,source,path,wheel_sha,lock_sha,stack)
                verify(receipt)
                for field,value in (("dependency_lock_sha256",None),("wheel_sha256","0"*64),
                                    ("source_tree","d"*40),("builder_sha256","0"*64),
                                    ("requested_dtype","bfloat16"),("modules",{})):
                    with self.subTest(field=field),self.assertRaises(ValueError):
                        verify(dict(receipt,**{field:value}))
                changed=copy.deepcopy(receipt)
                changed["version_policy"]["stack"]["triton_distribution_version"]="3.8.0+other"
                with self.assertRaises(ValueError):
                    verify(changed)
                changed=copy.deepcopy(receipt)
                changed["version_policy"]["method"]="unreviewed"
                with self.assertRaises(ValueError):
                    verify(changed)

    def test_actual_ed25519_signature_and_independent_key_digest(self):
        key,pub,sig,manifest=[self.root/n for n in ("private.pem","public.pem","sig","manifest.json")]
        manifest.write_text(json.dumps(self.manifest()))
        m.openssl("genpkey","-algorithm","ED25519","-out",key)
        m.openssl("pkey","-in",key,"-pubout","-out",pub)
        m.openssl("pkeyutl","-sign","-inkey",key,"-rawin","-in",manifest,"-out",sig)
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(m.signed_manifest(manifest,sha(manifest),pub,sha(pub),sig)["schema"],1)
        with self.assertRaises(ValueError):
            m.signed_manifest(manifest,sha(manifest),pub,"0"*64,sig)
        manifest.write_text('{"schema":2}')
        with self.assertRaises(subprocess.CalledProcessError):
            m.signed_manifest(manifest,sha(manifest),pub,sha(pub),sig)

    def test_git_status_assume_unchanged_does_not_hide_source_changes(self):
        repo=self.root/"repo"
        repo.mkdir()
        env={**os.environ,"GIT_AUTHOR_NAME":"Fixture","GIT_AUTHOR_EMAIL":"fixture@users.noreply.github.com",
             "GIT_COMMITTER_NAME":"Fixture","GIT_COMMITTER_EMAIL":"fixture@users.noreply.github.com"}
        def git(*args):
            return subprocess.check_output(["git","-C",str(repo),*args],env=env,stderr=subprocess.DEVNULL)
        git("init","-q")
        p=repo/"fixture.py"
        p.write_text("pass\n")
        git("add","fixture.py")
        git("commit","-qm","fixture")
        commit=git("rev-parse","HEAD").strip().decode()
        tree=git("rev-parse","HEAD^{tree}").strip().decode()
        self.assertEqual(m.verify_source_checkout(repo,commit,tree),{"fixture.py"})
        git("update-index","--assume-unchanged","fixture.py")
        p.write_text("else\n")
        self.assertEqual(git("status","--porcelain"),b"")
        with self.assertRaisesRegex(ValueError,"source bytes differ"):
            m.verify_source_checkout(repo,commit,tree)


if __name__=="__main__":
    unittest.main()
