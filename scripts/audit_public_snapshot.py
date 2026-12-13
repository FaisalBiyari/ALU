#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only public mirror and historical release audit; aggregate output only.

No historical code is executed, no credential is requested and no raw
findings, payloads or archives are uploaded. Not a private-term, hidden-ref,
legal-clearance or comprehensive secret scan.
"""
import argparse
import base64
import csv
from collections import Counter
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_public_release_privacy import ENV, RULES
from qualification_evidence import read_evidence_json, SHA256

MAX_BYTES = 128 * 1024**2
ALLOWED_HOSTS = {"github.com", "api.github.com", "release-assets.githubusercontent.com",
                 "objects.githubusercontent.com", "github-releases.githubusercontent.com"}
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
NAME = re.compile(r"[A-Za-z0-9_.+-]+")
OID = re.compile(r"[a-f0-9]{40}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_url(url):
    parts = urlsplit(url)
    require(parts.scheme == "https" and parts.hostname in ALLOWED_HOSTS
            and parts.username is None and parts.password is None
            and parts.port in (None,443), "unexpected download destination")
    return url


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, checked_url(newurl))


def download(url, max_bytes):
    req = Request(checked_url(url), headers={"User-Agent":"ALU-public-audit/1",
                                             "Accept":"application/vnd.github+json"})
    with build_opener(SafeRedirect()).open(req, timeout=60) as response:
        checked_url(response.geturl())
        data = response.read(max_bytes+1)
    require(len(data)<=max_bytes, "download exceeds approved bound")
    return data


def validate_manifest(value):
    require(isinstance(value,dict) and set(value)=={
        "schema","repository","release_id","tag","tag_commit","assets"}
        and type(value["schema"]) is int and value["schema"]==1
        and isinstance(value["repository"],str) and REPO.fullmatch(value["repository"])
        and type(value["release_id"]) is int and value["release_id"]>0
        and isinstance(value["tag"],str) and NAME.fullmatch(value["tag"])
        and isinstance(value["tag_commit"],str) and OID.fullmatch(value["tag_commit"])
        and isinstance(value["assets"],list) and 0<len(value["assets"])<=100,
        "invalid historical inventory")
    names,ids=set(),set()
    for row in value["assets"]:
        require(isinstance(row,dict) and set(row)=={"id","name","size","sha256"}
                and type(row["id"]) is int and row["id"]>0 and row["id"] not in ids
                and isinstance(row["name"],str) and NAME.fullmatch(row["name"])
                and row["name"] not in (".","..") and row["name"] not in names
                and type(row["size"]) is int and 0<row["size"]<=MAX_BYTES
                and isinstance(row["sha256"],str) and SHA256.fullmatch(row["sha256"]),
                "invalid historical asset identity")
        names.add(row["name"])
        ids.add(row["id"])
    return value


def verify_metadata(manifest, release):
    require(isinstance(release,dict) and release.get("id")==manifest["release_id"]
            and release.get("tag_name")==manifest["tag"]
            and not release.get("draft") and isinstance(release.get("assets"),list),
            "release identity changed")
    rows=[{"id":r["id"],"name":r["name"],"size":r["size"],
           "sha256":r.get("digest","").removeprefix("sha256:")}
          for r in release["assets"]]
    require(len(rows)==len(manifest["assets"])
            and sorted(rows,key=lambda x:x["id"])==sorted(manifest["assets"],key=lambda x:x["id"]),
            "release asset metadata changed")


def git(*args, cwd=None):
    env={**ENV,"GIT_TERMINAL_PROMPT":"0","GIT_CONFIG_COUNT":"0"}
    return subprocess.check_output(["git","-c","credential.helper=",
        "-c","core.hooksPath=/dev/null","-c","protocol.file.allow=never",
        "-c","protocol.ext.allow=never",*args],cwd=cwd,env=env,
        stderr=subprocess.DEVNULL,timeout=240)


def refs(data):
    result={}
    for line in data.splitlines():
        oid,ref=line.split(b"\t",1)
        require(re.fullmatch(rb"[a-f0-9]{40}",oid) and ref.startswith(b"refs/")
                and ref not in result,"invalid reference inventory")
        result[ref]=oid
    return result


def archive_members(archive):
    infos=archive.infolist()
    require(len(infos)<=10000 and sum(x.file_size for x in infos)<=MAX_BYTES,
            "archive exceeds inspection budget")
    names=set()
    for info in infos:
        name=info.filename
        mode=stat.S_IFMT(info.external_attr>>16)
        require(name not in names and not name.startswith("/") and "\\" not in name
                and all(x not in ("",".","..") for x in name.rstrip("/").split("/"))
                and mode in (0,stat.S_IFREG,stat.S_IFDIR)
                and not info.flag_bits&1, "unsafe or duplicate archive entry")
        names.add(name)
    return {x.filename for x in infos if not x.is_dir()}


def wheel_review(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names=archive_members(archive)
        records=[n for n in names if n.endswith(".dist-info/RECORD")]
        require(len(records)==1,"invalid wheel RECORD inventory")
        record=records[0]
        prefix=record.removesuffix("RECORD")
        require(prefix+"METADATA" in names and prefix+"WHEEL" in names,
                "missing wheel metadata")
        rows={}
        for row in csv.reader(io.StringIO(archive.read(record).decode("utf-8"))):
            require(len(row)==3 and row[0] not in rows,"duplicate or invalid RECORD row")
            rows[row[0]]=row[1:]
        signatures={record+".jws",record+".p7s"} & names
        require(set(rows)==names-signatures and rows[record]==["",""],
                "incomplete wheel RECORD coverage")
        for name,(digest,size) in rows.items():
            if name==record:
                continue
            algorithm,separator,expected=digest.partition("=")
            require(separator=="=" and algorithm in ("sha256","sha384","sha512"),
                    "unsupported RECORD digest")
            raw=archive.read(name)
            actual=base64.urlsafe_b64encode(hashlib.new(algorithm,raw).digest()).decode().rstrip("=")
            require(actual==expected and str(len(raw))==size,"wheel RECORD mismatch")
        meta=BytesParser().parsebytes(archive.read(prefix+"METADATA"))
        require(len(meta.get_all("Name",[]))==1 and len(meta.get_all("Version",[]))==1,
                "ambiguous wheel metadata")
        license_paths=[n for n in names if n.startswith(prefix) and
                       Path(n).name.lower().startswith(("license","copying","notice"))]
        return {"record_ok":True,"license_present":bool(license_paths),
                "signature_members":len(signatures)}


def archive_review(assets, manifest, mirror):
    result={"wheel_count":0,"wheel_record_failures":0,"wheel_without_license_file":0,
            "bundle_count":0,"bundle_wheel_copies":0,"bundle_copy_mismatches":0,
            "archived_script_matches":0,"archived_script_mismatches":0,"archive_failures":0}
    wheel_hashes={r["name"]:r["sha256"] for r in manifest["assets"] if r["name"].endswith(".whl")}
    script_hashes={r["name"]:r["sha256"] for r in manifest["assets"] if r["name"].endswith(".sh")}
    copies=set()
    for row in manifest["assets"]:
        name=row["name"]
        raw=(assets/name).read_bytes()
        if name.endswith(".whl"):
            result["wheel_count"]+=1
            try:
                review=wheel_review(raw)
                result["wheel_without_license_file"]+=int(not review["license_present"])
            except (ValueError,OSError,KeyError,RuntimeError,zipfile.BadZipFile,UnicodeError):
                result["wheel_record_failures"]+=1
        elif name.endswith(".zip"):
            result["bundle_count"]+=1
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    names=archive_members(archive)
                    seen=set()
                    for member in sorted(names):
                        base=Path(member).name
                        if base.endswith((".whl",".sh")):
                            expected=wheel_hashes.get(base,script_hashes.get(base))
                            matches=(expected is not None and base not in seen and
                                     hashlib.sha256(archive.read(member)).hexdigest()==expected)
                            seen.add(base)
                            if base.endswith(".whl"):
                                result["bundle_wheel_copies"]+=1
                                result["bundle_copy_mismatches"]+=int(not matches)
                                if matches:
                                    copies.add(base)
                            elif not matches:
                                result["bundle_copy_mismatches"]+=1
            except (ValueError,OSError,KeyError,RuntimeError,zipfile.BadZipFile,UnicodeError):
                result["archive_failures"]+=1
        elif name.endswith(".sh"):
            try:
                original=git("show","refs/heads/main:scripts/deprecated/"+name,cwd=mirror)
                match=hashlib.sha256(original).hexdigest()==row["sha256"]
            except subprocess.SubprocessError:
                match=False
            result["archived_script_matches"]+=int(match)
            result["archived_script_mismatches"]+=int(not match)
    result["bundle_missing_wheel_copies"]=len(set(wheel_hashes)-copies)
    return result


def classify_review_records(output, expected_count, current_oids):
    """Count rule and scope only. Do not expose locations or matched values."""
    known=set(RULES) | {"non-noreply-email","sensitive-filename"}
    scope=Counter()
    by_rule=Counter()
    for line in output.splitlines():
        if not line.startswith("REVIEW "):
            continue
        match=re.fullmatch(r"REVIEW (\S+) rule=([a-z0-9-]+) matches=([1-9]\d*)",line)
        require(match is not None and match[2] in known,"unexpected privacy record")
        location,rule=match[1],match[2]
        if location.startswith("git:"):
            oid=location.split(":",1)[1].split("/",1)[0]
            require(OID.fullmatch(oid),"unexpected object identifier")
            category="current_tree" if oid in current_oids else "history_or_other_ref"
        elif location.startswith("git-ref-"):
            category="ref_name"
        elif location.startswith("asset-sha256:"):
            category="historical_asset"
        else:
            raise ValueError("unexpected privacy record scope")
        by_rule[rule]+=1
        scope[category]+=1
    require(sum(by_rule.values())==expected_count,"incomplete review classification")
    return {"privacy_records_by_rule":dict(sorted(by_rule.items())),
            "privacy_records_by_scope":dict(sorted(scope.items()))}


def current_tree_objects(mirror, approved_head):
    tree=git("rev-parse",approved_head+"^{tree}",cwd=mirror).strip().decode("ascii")
    result={tree}
    for entry in git("ls-tree","-r","-t","-z",approved_head,cwd=mirror).split(b"\0"):
        if not entry:
            continue
        metadata,_=entry.split(b"\t",1)
        _,kind,oid=metadata.split(b" ")
        if kind in (b"tree",b"blob"):
            result.add(oid.decode("ascii"))
    return result


def audit(manifest, approved_head):
    repository=manifest["repository"]
    remote="https://github.com/"+repository+".git"
    api="https://api.github.com/repos/"+repository+"/releases/"+str(manifest["release_id"])
    before=refs(git("ls-remote","--refs",remote))
    require(before.get(b"refs/heads/main")==approved_head.encode(),"main moved before audit")
    require(before.get(("refs/tags/"+manifest["tag"]).encode())==manifest["tag_commit"].encode(),
            "historical tag changed")
    with tempfile.TemporaryDirectory(prefix="alu-public-audit-") as tmp:
        root=Path(tmp)
        mirror=root/"mirror.git"
        git("clone","--mirror","--quiet",remote,str(mirror))
        local=refs(git("for-each-ref","--format=%(objectname)%09%(refname)",cwd=mirror))
        require(local==before,"mirror differs from server-advertised refs")
        git("fsck","--full","--no-reflogs",cwd=mirror)
        verify_metadata(manifest,json.loads(download(api,4*1024**2)))
        assets=root/"assets"
        assets.mkdir(mode=0o700)
        for row in manifest["assets"]:
            url="https://github.com/"+repository+"/releases/download/"+quote(manifest["tag"],safe="")+"/"+quote(row["name"],safe="")
            data=download(url,row["size"])
            require(len(data)==row["size"] and hashlib.sha256(data).hexdigest()==row["sha256"],
                    "downloaded release asset identity mismatch")
            (assets/row["name"]).write_bytes(data)
        approved=root/"assets.json"
        approved.write_text(json.dumps({"schema":1,"assets":[{k:r[k] for k in ("name","size","sha256")}
                                                            for r in manifest["assets"]]}))
        # Capture all scanner output locally; emit neither object identifiers,
        # matched values, archive names nor private-term data in public CI.
        scan=subprocess.run([sys.executable,"-I",str(ROOT/"scripts/check_public_release_privacy.py"),
                            "--repo",str(mirror),"--assets",str(assets),
                            "--expected-assets",str(len(manifest["assets"])),
                            "--asset-manifest",str(approved)],
                            capture_output=True,text=True,timeout=600)
        summary=re.findall(r"^SUMMARY objects=(\d+) assets=(\d+) review_records=(\d+) incomplete=(\d+)$",
                           scan.stdout,re.M)
        require(len(summary)==1 and scan.returncode in (0,1,2),"privacy scanner incomplete")
        objects,count,findings,gaps=map(int,summary[0])
        require(count==len(manifest["assets"]) and objects>0,"incomplete scan coverage")
        require(scan.returncode==(2 if gaps else 1 if findings else 0),"scanner summary inconsistent")
        classes=classify_review_records(scan.stdout,findings,current_tree_objects(mirror,approved_head))
        archives=archive_review(assets,manifest,mirror)
        require(before==refs(git("ls-remote","--refs",remote)),"remote references changed")
        verify_metadata(manifest,json.loads(download(api,4*1024**2)))
        report={"scope":"public-advertised-ref-and-approved-historical-asset-screen",
                "commit":approved_head,"refs":len(before),"objects":objects,"assets":count,
                "privacy_review_records":findings,"privacy_incomplete":gaps,
                **classes,**archives}
        print(json.dumps(report,sort_keys=True))
        return 2 if gaps else 1 if findings or any(archives[k] for k in (
            "wheel_record_failures","wheel_without_license_file","bundle_copy_mismatches",
            "archived_script_mismatches","archive_failures","bundle_missing_wheel_copies")) else 0


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--repository",required=True)
    args=parser.parse_args()
    try:
        manifest=validate_manifest(read_evidence_json(args.manifest,4*1024**2))
        require(args.repository==manifest["repository"] and OID.fullmatch(args.commit),
                "unapproved repository or source identity")
        return audit(manifest,args.commit)
    except Exception as exc:
        # Even exception strings can expose private refs, paths or payload data.
        print("Public audit incomplete; error class="+type(exc).__name__,file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
