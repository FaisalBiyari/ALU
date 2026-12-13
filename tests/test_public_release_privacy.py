# SPDX-License-Identifier: GPL-3.0-only
"""Integration tests for the privacy gate using entirely synthetic fixtures."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCANNER = Path(__file__).resolve().parents[1] / "scripts" / "check_public_release_privacy.py"
FAKE_TOKEN = "ghp_" + "Z" * 36
FAKE_PRIVATE_TERM = "fixture-" + "private-host"


class PrivacyGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.env = dict(os.environ)
        self.env.update(GIT_AUTHOR_NAME="Fixture", GIT_COMMITTER_NAME="Fixture",
                        GIT_AUTHOR_EMAIL="fixture@users.noreply.github.com",
                        GIT_COMMITTER_EMAIL="fixture@users.noreply.github.com")
        self.git("init", "-q", "-b", "main")
        (self.repo / "README").write_text("Public fixture\n")
        self.commit("Initial fixture")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, env=self.env, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-qm", message)

    def scan(self, *args, repo=None, env=None):
        result = subprocess.run([sys.executable, "-I", str(SCANNER), "--repo",
                                 str(repo or self.repo), *args],
                                capture_output=True, text=True, check=False, env=env)
        self.assertNotIn(FAKE_TOKEN, result.stdout + result.stderr)
        self.assertNotIn(FAKE_PRIVATE_TERM, result.stdout + result.stderr)
        return result

    def test_clean_history(self):
        result = self.scan("--history-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("incomplete=0", result.stdout)

    def test_deleted_historical_file(self):
        path = self.repo / ".env"
        path.write_text(FAKE_TOKEN)
        self.commit("Add synthetic fixture")
        path.unlink()
        self.commit("Delete synthetic fixture")
        result = self.scan("--history-only")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("rule=github-token", result.stdout)
        self.assertIn("rule=sensitive-filename", result.stdout)

    def test_private_ref_name(self):
        self.git("branch", FAKE_PRIVATE_TERM)
        terms = self.root / "terms"
        terms.write_text(FAKE_PRIVATE_TERM + "\n")
        result = self.scan("--history-only", "--private-terms", str(terms))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"REVIEW git-ref-\d+ rule=private-term-1")

    def asset_manifest(self, assets):
        path = self.root / "asset-manifest.json"
        rows = [{"name": p.name, "size": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in sorted(assets.iterdir())]
        path.write_text(json.dumps({"schema":1,"assets":rows}))
        return path

    def test_nested_archive(self):
        assets = self.root / "assets"
        assets.mkdir()
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("fixture.txt", FAKE_TOKEN)
        with zipfile.ZipFile(assets / "release.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("nested.whl", inner.getvalue())
        manifest = self.asset_manifest(assets)
        result = self.scan("--assets", str(assets), "--expected-assets", "1",
                           "--asset-manifest",str(manifest))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"asset-sha256:[0-9a-f]+/member-1/member-1 rule=github-token")

    def test_incomplete_asset_inventory(self):
        assets = self.root / "assets"
        assets.mkdir()
        (assets / "broken.whl").write_bytes(b"not a ZIP")
        result = self.scan("--assets", str(assets), "--expected-assets", "2")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("unexpected-asset-count", result.stdout)
        self.assertIn("invalid-zip-asset", result.stdout)

    def test_asset_identity_and_count_only_are_not_equivalent(self):
        assets = self.root / "assets"
        assets.mkdir()
        asset = assets / "artifact.txt"
        asset.write_text("approved payload")
        manifest = self.asset_manifest(assets)
        args = ("--assets", str(assets), "--expected-assets", "1")
        result = self.scan(*args)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("independently-approved-asset-manifest-required",result.stdout)
        result = self.scan(*args,"--asset-manifest",str(manifest))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        asset.write_text("substituted data")
        result = self.scan(*args,"--asset-manifest",str(manifest))
        self.assertEqual(result.returncode, 2)
        self.assertIn("asset-identity-mismatch",result.stdout)
        asset.rename(assets/"another.txt")
        result = self.scan(*args,"--asset-manifest",str(manifest))
        self.assertEqual(result.returncode, 2)
        self.assertIn("asset-manifest-inventory-mismatch",result.stdout)

    def test_manifest_duplicate_entries_and_unsafe_names_fail_closed(self):
        assets=self.root/"assets"
        assets.mkdir()
        (assets/"artifact.txt").write_text("approved")
        manifest=self.asset_manifest(assets)
        data=json.loads(manifest.read_text())
        data["assets"].append(data["assets"][0])
        manifest.write_text(json.dumps(data))
        args=("--assets",str(assets),"--expected-assets","1","--asset-manifest",str(manifest))
        self.assertEqual(self.scan(*args).returncode,2)
        data["assets"]=data["assets"][:1]
        data["assets"][0]["name"]="../artifact.txt"
        manifest.write_text(json.dumps(data))
        self.assertEqual(self.scan(*args).returncode,2)

    def test_git_environment_cannot_redirect_scan(self):
        (self.repo/"fixture").write_text(FAKE_TOKEN)
        self.commit("Add synthetic fixture")
        empty=self.root/"empty"
        subprocess.run(["git","init","-q",str(empty)],env=self.env,check=True,capture_output=True)
        env=dict(self.env,GIT_DIR=str(empty/".git"),GIT_WORK_TREE=str(empty))
        result=self.scan("--history-only",env=env)
        self.assertEqual(result.returncode,1,result.stdout+result.stderr)
        self.assertIn("rule=github-token",result.stdout)

    def test_subdirectory_and_incomplete_object_store(self):
        sub=self.repo/"subdir"
        sub.mkdir()
        result=self.scan("--history-only",repo=sub)
        self.assertEqual(result.returncode,2)
        self.assertIn("repository-root-mismatch",result.stdout)
        self.git("config","remote.origin.promisor","true")
        result=self.scan("--history-only")
        self.assertEqual(result.returncode,2)
        self.assertIn("partial-or-promisor-clone",result.stdout)
        self.git("config","--unset","remote.origin.promisor")
        grafts=self.repo/".git/info/grafts"
        oid=subprocess.check_output(["git","rev-parse","HEAD"],cwd=self.repo,env=self.env)
        grafts.write_bytes(oid)
        result=self.scan("--history-only")
        self.assertEqual(result.returncode,2)
        self.assertIn("grafted-history",result.stdout)

    def test_mirror_and_linked_worktree_shared_git_directory(self):
        mirror=self.root/"mirror.git"
        self.git("clone","-q","--mirror",str(self.repo),str(mirror))
        self.assertEqual(self.scan("--history-only",repo=mirror).returncode,0)
        worktree=self.root/"linked"
        self.git("worktree","add","-q","-b","fixture-linked",str(worktree))
        self.assertEqual(self.scan("--history-only",repo=worktree).returncode,0)
        oid=subprocess.check_output(["git","rev-parse","HEAD"],cwd=self.repo,env=self.env)
        (self.repo/".git/info/grafts").write_bytes(oid)
        result=self.scan("--history-only",repo=worktree)
        self.assertEqual(result.returncode,2)
        self.assertIn("grafted-history",result.stdout)
        (self.repo/".git/info/grafts").unlink()
        (mirror/"objects/info/alternates").write_text(str(self.repo/".git/objects")+"\n")
        result=self.scan("--history-only",repo=mirror)
        self.assertEqual(result.returncode,2)
        self.assertIn("alternate-object-store",result.stdout)

    def test_asset_symlink_and_fifo_are_not_read(self):
        assets=self.root/"assets"
        assets.mkdir()
        target=self.root/"target"
        target.write_text("fixture")
        (assets/"link").symlink_to(target)
        os.mkfifo(assets/"fifo")
        result=self.scan("--assets",str(assets),"--expected-assets","2")
        self.assertEqual(result.returncode,2)
        self.assertEqual(result.stdout.count("not-regular-file"),1)
        self.assertIn("reason=OSError",result.stdout)

    def test_unsupported_compressed_format_is_not_cleared(self):
        assets=self.root/"assets"
        assets.mkdir()
        (assets/"compressed.bin").write_bytes(bytes.fromhex("28b52ffd"))
        manifest=self.asset_manifest(assets)
        result=self.scan("--assets",str(assets),"--expected-assets","1","--asset-manifest",str(manifest))
        self.assertEqual(result.returncode,2)
        self.assertIn("non-zip-archive-needs-separate-scan",result.stdout)

    def test_shallow_clone(self):
        shallow = self.root / "shallow"
        self.git("clone", "-q", "--depth", "1", self.repo.as_uri(), str(shallow))
        result = self.scan("--history-only", repo=shallow)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("shallow-clone", result.stdout)

    def test_short_private_term(self):
        terms = self.root / "terms"
        terms.write_text("abc\n")
        result = self.scan("--history-only", "--private-terms", str(terms))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("term-too-short", result.stdout)


if __name__ == "__main__":
    unittest.main()
