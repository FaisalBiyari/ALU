#!/usr/bin/env python3
"""Read-only, redacted privacy screen for reachable Git objects and release ZIPs."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import io
import lzma
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import zipfile
import zlib

RULES = {
    "private-key": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "github-token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{40,})\b",
    "aws-key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "hf-token": rb"\bhf_[A-Za-z0-9]{20,}\b",
    "openai-token": rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b",
    "slack-token": rb"\bxox[baprs]-[A-Za-z0-9-]{15,}\b",
    "google-key": rb"\bAIza[A-Za-z0-9_-]{35}\b",
    "jwt": rb"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{12,}\b",
    "url-credentials": rb"https?://[^/\s:@]+:[^/\s@]+@",
    "literal-credential": rb"(?i)\b(?:password|passwd|api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|client[_-]?secret)\s*[:=]\s*[\"'][^\"'\s$]{8,}[\"']",
    "private-ipv4": rb"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b",
    "absolute-local-path": rb"/(?:home|Users|srv|sync|mnt)/[A-Za-z0-9_.-]+(?:/[^\s\x00\"']+)?",
    "internal-url": rb"https?://[A-Za-z0-9.-]+\.(?:local|lan|internal)(?:[:/\s]|$)",
}
RULES = {name: re.compile(pattern) for name, pattern in RULES.items()}
EMAIL = re.compile(rb"\b[A-Za-z0-9_.+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PRIVATE_NAME = re.compile(rb"(?:\.env(?:\..+)?|\.netrc|credentials\.json|secrets\.json|id_(?:rsa|ed25519|ecdsa|dsa)|.+\.(?:key|pem|pfx|p12|kdbx))$", re.I)
SAFE_EXAMPLES = {b".env.example", b".env.sample", b".env.template"}
# A caller's Git environment must not silently select another repository,
# object database, namespace or synthetic history instead of --repo.
GIT_REDIRECTS = {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                 "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                 "GIT_NAMESPACE", "GIT_SHALLOW_FILE", "GIT_GRAFT_FILE",
                 "GIT_REPLACE_REF_BASE", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS",
                 "GIT_CONFIG_COUNT", "GIT_PREFIX", "GIT_CEILING_DIRECTORIES",
                 "GIT_DISCOVERY_ACROSS_FILESYSTEM", "GIT_QUARANTINE_PATH"}
ENV = {k: v for k,v in os.environ.items()
       if k not in GIT_REDIRECTS and not k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
ENV.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1",
           GIT_GRAFT_FILE=os.devnull, GIT_CONFIG_NOSYSTEM="1",
           GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_MANIFEST_BYTES = 4 * 1024**2


class Audit:
    def __init__(self, max_bytes, terms):
        self.max_bytes = max_bytes
        self.terms = terms
        self.findings = self.gaps = self.objects = self.assets = 0
        self.archive_members = self.archive_bytes = 0

    def report(self, location, rule, count):
        if count:
            self.findings += 1
            print(f"REVIEW {location} rule={rule} matches={count}")

    def gap(self, location, reason):
        self.gaps += 1
        print(f"INCOMPLETE {location} reason={reason}")

    def scan_bytes(self, data, location):
        for name, rule in RULES.items():
            self.report(location, name, sum(1 for _ in rule.finditer(data)))
        emails = (m.group().lower().rsplit(b"@", 1)[1] for m in EMAIL.finditer(data))
        self.report(location, "non-noreply-email", sum(
            1 for domain in emails if domain != b"users.noreply.github.com"
            and domain != b"noreply.github.com"))
        for i, term in enumerate(self.terms, 1):
            self.report(location, f"private-term-{i}", data.count(term))

    def scan_name(self, name, location):
        self.scan_bytes(name, location)
        base = name.replace(b"\\", b"/").rsplit(b"/", 1)[-1].lower()
        self.report(location, "sensitive-filename", int(
            base not in SAFE_EXAMPLES and bool(PRIVATE_NAME.fullmatch(base))))

    def scan_tree(self, data, location, hash_bytes):
        pos = index = 0
        while pos < len(data):
            space = data.index(b" ", pos)
            end = data.index(b"\0", space + 1)
            mode, name = data[pos:space], data[space + 1:end]
            index += 1
            self.scan_name(name, f"{location}/entry-{index}")
            if mode == b"160000":
                self.gap(f"{location}/entry-{index}", "submodule-not-scanned")
            pos = end + 1 + hash_bytes
        if pos != len(data):
            self.gap(location, "invalid-tree-size")

    def scan_content(self, data, location, depth=0):
        if depth == 0:
            self.archive_members = self.archive_bytes = 0
        self.scan_bytes(data, location)
        if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            self.gap(location, "git-lfs-pointer-not-payload")
        stream = io.BytesIO(data)
        if not zipfile.is_zipfile(stream):
            if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
                self.gap(location, "invalid-zip")
            elif data.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00", b"7z\xbc\xaf\x27\x1c",
                                  b"\x28\xb5\x2f\xfd", b"\x04\x22\x4d\x18", b"Rar!\x1a\x07",
                                  b"!<arch>\n")) or data[257:262] == b"ustar":
                self.gap(location, "non-zip-archive-needs-separate-scan")
            return
        if depth >= 3:
            self.gap(location, "archive-depth-limit")
            return
        try:
            with zipfile.ZipFile(stream) as archive:
                members = archive.infolist()
                if len(members) > 10000 or sum(m.file_size for m in members) > 4 * self.max_bytes:
                    self.gap(location, "archive-budget-exceeded")
                    return
                # Share a budget across all nested archives in a top-level
                # object; independent per-archive limits permit multiplicative expansion.
                self.archive_members += len(members)
                self.archive_bytes += sum(m.file_size for m in members)
                if self.archive_members > 10000 or self.archive_bytes > 4 * self.max_bytes:
                    self.gap(location, "nested-archive-budget-exceeded")
                    return
                for i, member in enumerate(members, 1):
                    child = f"{location}/member-{i}"
                    self.scan_name(member.filename.encode("utf-8", "surrogatepass"), child)
                    if member.is_dir():
                        continue
                    if member.file_size > self.max_bytes:
                        self.gap(child, "member-too-large")
                        continue
                    try:
                        with archive.open(member) as handle:
                            payload = handle.read(self.max_bytes + 1)
                        if len(payload) > self.max_bytes or len(payload) != member.file_size:
                            self.gap(child, "member-size-mismatch")
                        else:
                            self.scan_content(payload, child, depth + 1)
                    except (OSError, RuntimeError, ValueError, NotImplementedError, zipfile.BadZipFile, lzma.LZMAError, zlib.error) as exc:
                        self.gap(child, type(exc).__name__)
        except (OSError, RuntimeError, ValueError, NotImplementedError, zipfile.BadZipFile, lzma.LZMAError, zlib.error) as exc:
            self.gap(location, type(exc).__name__)


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, env=ENV, stderr=subprocess.DEVNULL)


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise EOFError("short object read")
    return data


def common_git_dir(repo):
    # --git-path info/grafts honors GIT_GRAFT_FILE, which we deliberately
    # set to /dev/null. Inspect the physical shared Git directory instead.
    path = Path(os.fsdecode(git(repo, "rev-parse", "--git-common-dir").rstrip(b"\n")))
    return (path if path.is_absolute() else repo / path).resolve(strict=True)


def ref_snapshot(repo):
    refs = git(repo, "for-each-ref", "--format=%(objectname) %(refname)").splitlines()
    # HEAD can be detached or point outside the advertised ref list.
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=repo, env=ENV,
                          capture_output=True, check=False)
    return refs, head.stdout.strip() if head.returncode == 0 else None


def scan_git(repo, audit):
    repo = Path(repo).resolve(strict=True)
    # Reject accidentally scanning a parent repository from an unrelated directory.
    root = Path(os.fsdecode(git(repo, "rev-parse", "--absolute-git-dir").rstrip(b"\n")))
    bare = git(repo, "rev-parse", "--is-bare-repository").strip() == b"true"
    actual = root.resolve() if bare else Path(os.fsdecode(
        git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
    if actual != repo:
        audit.gap("git", "repository-root-mismatch")
        return
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        audit.gap("git", "shallow-clone")
    config = subprocess.run(["git", "config", "--local", "--get-regexp",
                             r"^(extensions\.partialclone|remote\..*\.promisor)$"],
                            cwd=repo, env=ENV, capture_output=True, check=False)
    if config.returncode == 0:
        audit.gap("git", "partial-or-promisor-clone")
    elif config.returncode != 1:
        audit.gap("git", "local-config-unavailable")
    common = common_git_dir(repo)
    for name, reason in (("info/grafts", "grafted-history"),
                         ("objects/info/alternates", "alternate-object-store"),
                         ("objects/info/http-alternates", "alternate-object-store")):
        path = common / name
        if path.is_file() and path.stat().st_size:
            audit.gap("git", reason)
    hash_bytes = {b"sha1": 20, b"sha256": 32}[git(repo, "rev-parse", "--show-object-format").strip()]
    snapshot = ref_snapshot(repo)
    for i, ref in enumerate(snapshot[0], 1):
        audit.scan_name(ref.split(b" ",1)[1], f"git-ref-{i}")
    oids = sorted(set(git(repo, "rev-list", "--objects", "--all", "--no-object-names").splitlines()))
    if not oids:
        audit.gap("git", "no-reachable-objects")
        return
    proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo, env=ENV,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for oid in oids:
            location = "git:" + oid.decode("ascii")
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            if len(header) != 3 or header[0] != oid:
                audit.gap(location, "missing-or-unexpected-object")
                if len(header) != 2 or header[-1] != b"missing":
                    raise ValueError("unexpected batch header")
                continue
            _, kind, size = header
            size = int(size)
            if size > audit.max_bytes:
                audit.gap(location, "object-too-large")
                remaining = size
                while remaining:
                    n = min(remaining, 1024 * 1024)
                    read_exact(proc.stdout, n)
                    remaining -= n
                read_exact(proc.stdout, 1)
                continue
            data = read_exact(proc.stdout, size)
            if read_exact(proc.stdout, 1) != b"\n":
                raise ValueError("unexpected object delimiter")
            audit.objects += 1
            if kind == b"tree":
                audit.scan_tree(data, location, hash_bytes)
            else:
                audit.scan_content(data, location)
        proc.stdin.close()
        if proc.wait():
            audit.gap("git", "cat-file-failed")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.stdout.close()
    if ref_snapshot(repo) != snapshot:
        audit.gap("git", "refs-changed-during-scan")


def load_asset_manifest(path):
    """Independently obtained name, size and SHA-256, never filenames in output."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qualification_evidence import read_evidence_json
    data = read_evidence_json(path, MAX_MANIFEST_BYTES, label="asset manifest")
    if (not isinstance(data, dict) or set(data) != {"schema","assets"}
            or type(data["schema"]) is not int or data["schema"] != 1
            or not isinstance(data["assets"], list) or not data["assets"]):
        raise ValueError("invalid asset manifest")
    result = {}
    for row in data["assets"]:
        if not isinstance(row, dict) or set(row) != {"name","size","sha256"}:
            raise ValueError("invalid asset entry")
        name = row["name"]
        if (not isinstance(name,str) or not name or name in (".","..")
                or "/" in name or "\\" in name or any(ord(c) < 32 for c in name)
                or name in result or type(row["size"]) is not int or row["size"] < 0
                or not isinstance(row["sha256"],str) or not SHA256.fullmatch(row["sha256"])):
            raise ValueError("invalid asset identity")
        result[name] = row
    return result


def scan_assets(directory, expected, audit, manifest=None):
    entries = sorted(directory.iterdir())
    if len(entries) != expected:
        audit.gap("assets", "unexpected-asset-count")
    if manifest is None:
        audit.gap("assets", "independently-approved-asset-manifest-required")
    elif len(manifest) != expected or set(manifest) != {p.name for p in entries}:
        audit.gap("assets", "asset-manifest-inventory-mismatch")
    for i, path in enumerate(entries, 1):
        location = f"asset-{i}"
        try:
            # Use the same opened regular file for the size check and scan.
            # Do not follow final-component symlinks or wait on a FIFO.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd,"rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode):
                    audit.gap(location,"not-regular-file")
                    continue
                if info.st_size > audit.max_bytes:
                    audit.gap(location,"asset-too-large")
                    continue
                data = handle.read(audit.max_bytes + 1)
            if len(data) > audit.max_bytes:
                audit.gap(location, "asset-too-large")
                continue
            sha = hashlib.sha256(data).hexdigest()
            location = "asset-sha256:" + sha
            if manifest is not None:
                row = manifest.get(path.name)
                if row is None or row["size"] != len(data) or row["sha256"] != sha:
                    audit.gap(location, "asset-identity-mismatch")
            audit.scan_name(os.fsencode(path.name), location)
            if path.suffix.lower() in {".zip", ".whl"} and not zipfile.is_zipfile(io.BytesIO(data)):
                audit.gap(location, "invalid-zip-asset")
            audit.scan_content(data, location)
            audit.assets += 1
        except (OSError, ValueError) as exc:
            audit.gap(location, type(exc).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--history-only", action="store_true")
    scope.add_argument("--assets", type=Path, help="directory of downloaded release assets")
    parser.add_argument("--expected-assets", type=int)
    parser.add_argument("--asset-manifest", type=Path,
                        help="private independently approved JSON asset identities")
    parser.add_argument("--private-terms", type=Path, help="private file with one literal per line")
    parser.add_argument("--max-mib", type=int, default=128)
    args = parser.parse_args()
    if args.max_mib < 1 or (args.assets is not None and (args.expected_assets is None or args.expected_assets < 1)):
        parser.error("positive --max-mib and, with --assets, positive --expected-assets required")
    if args.asset_manifest is not None and args.assets is None:
        parser.error("--asset-manifest requires --assets")
    audit = Audit(args.max_mib * 1024 * 1024, [])
    try:
        if args.private_terms:
            for line in args.private_terms.read_bytes().splitlines():
                if not line.strip() or line.startswith(b"#"):
                    continue
                if len(line) < 4:
                    audit.gap("private-terms", "term-too-short")
                else:
                    audit.terms.append(line)
        scan_git(args.repo, audit)
        if args.assets is not None:
            manifest = load_asset_manifest(args.asset_manifest) if args.asset_manifest else None
            scan_assets(args.assets, args.expected_assets, audit, manifest)
        else:
            print("SCOPE history-only; downloadable release assets not inspected")
    except (OSError, ValueError, EOFError, KeyError, subprocess.SubprocessError) as exc:
        audit.gap("scan", type(exc).__name__)
    print(f"SUMMARY objects={audit.objects} assets={audit.assets} review_records={audit.findings} incomplete={audit.gaps}")
    return 2 if audit.gaps else 1 if audit.findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
