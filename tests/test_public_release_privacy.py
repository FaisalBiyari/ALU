# SPDX-License-Identifier: GPL-3.0-only
"""Integration tests for the privacy gate using entirely synthetic fixtures."""
import io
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

    def scan(self, *args, repo=None):
        result = subprocess.run([sys.executable, str(SCANNER), "--repo",
                                 str(repo or self.repo), *args],
                                capture_output=True, text=True, check=False)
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

    def test_nested_archive(self):
        assets = self.root / "assets"
        assets.mkdir()
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("fixture.txt", FAKE_TOKEN)
        with zipfile.ZipFile(assets / "release.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("nested.whl", inner.getvalue())
        result = self.scan("--assets", str(assets), "--expected-assets", "1")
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
