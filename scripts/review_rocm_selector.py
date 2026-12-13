#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reconcile the exact observed ROCm 10.0.0 selector with public Git objects.

Static only: do not import, extract to a live environment or execute the sdist.
An observed public object is not proof of the original release commit.
"""
import ast
import base64
import configparser
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler

sys.path.insert(0,str(Path(__file__).resolve().parent))
from research_rocm_archives import download, selector, MAX_SOURCE, require
from qualification_evidence import read_evidence_json

ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA="65b5982249612a310135f5e061b9f28909e8ad718a1ddb3f1abba92298b7216b"
DIST="src/rocm_sdk/_dist_info.py"
GENERATOR="d993dcd7a8001ae7a46c170d90d6012ce15f4af8"
MAX_CONTROL=2*1024**2
GIT_OID=re.compile(r"[a-f0-9]{40}")
TARGET=re.compile(r"gfx[0-9A-Za-z_-]+(?::xnack[+-])?")
TEMPLATE_FIELDS=("AVAILABLE_TARGET_FAMILIES","LINUX_TARGET_FAMILIES","WINDOWS_TARGET_FAMILIES")
LIBRARIES_LINE='ALL_PACKAGES["libraries"].dist_package_template = "rocm-sdk-libraries"'
UPSTREAM_API="https://api.github.com/repos/ROCm/TheRock/git/blobs/"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("unexpected public Git object redirect")


def git_blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def upstream_blob(oid):
    require(isinstance(oid,str) and GIT_OID.fullmatch(oid),"invalid public blob identity")
    request=Request(UPSTREAM_API+oid,headers={"Accept":"application/vnd.github+json",
                                            "User-Agent":"ALU-selector-source-review/1"})
    with build_opener(ProxyHandler({}),NoRedirect()).open(request,timeout=30) as response:
        require(response.geturl()==UPSTREAM_API+oid,"unexpected public object URL")
        data=response.read(MAX_CONTROL+1)
    require(len(data)<=MAX_CONTROL,"public blob response exceeds bound")
    value=json.loads(data)
    require(value.get("sha")==oid and value.get("encoding")=="base64"
            and type(value.get("size")) is int and isinstance(value.get("content"),str),
            "unexpected public Git object response")
    raw=base64.b64decode("".join(value["content"].splitlines()),validate=True)
    require(len(raw)==value["size"] and git_blob(raw)==oid,"public object digest mismatch")
    return raw


def generated(raw):
    marker=list(re.finditer(rb"(?m)^__version__ = ['\"]10\.0\.0['\"]\n",raw))
    require(len(marker)==1,"generated selector version marker ambiguous")
    prefix,trailer=raw[:marker[0].start()],raw[marker[0].start():]
    require(0<len(prefix)<MAX_CONTROL and 0<len(trailer)<=32768 and trailer.endswith(b"\n"),
            "generated selector boundary invalid")
    lines=trailer.decode("ascii").splitlines()
    require(5<=len(lines)<=400,"generated line budget")
    def literal(line,start,end=""):
        require(line.startswith(start) and line.endswith(end),"unreviewed generated expression")
        value=ast.literal_eval(line[len(start):len(line)-len(end) if end else len(line)])
        require(isinstance(value,str) and len(value)<=128,"invalid generated string")
        require(line==start+repr(value)+end,"noncanonical generated literal")
        return value
    require(literal(lines[0],"__version__ = ")=="10.0.0","wrong selector version")
    nonce=literal(lines[1],"PY_PACKAGE_SUFFIX_NONCE = ")
    require(re.fullmatch(r"[A-Za-z0-9_.-]{0,128}",nonce),"invalid generated suffix")
    require(lines[2]==LIBRARIES_LINE,"unexpected libraries template")
    default=literal(lines[3],"DEFAULT_TARGET_FAMILY = ")
    pos=4
    groups={}
    for field in TEMPLATE_FIELDS:
        values=[]
        while pos<len(lines) and lines[pos].startswith(field+".append("):
            value=literal(lines[pos],field+".append(",")")
            require(TARGET.fullmatch(value) and value not in values and len(values)<128,
                    "invalid generated target")
            values.append(value)
            pos+=1
        groups[field]=values
    require(lines[pos:]==["THIS_TARGET_FAMILY = None","THIS_PACKAGE_ENTRY = ALL_PACKAGES['meta']"],
            "unreviewed generated statements")
    available=set(groups[TEMPLATE_FIELDS[0]])
    linux=set(groups[TEMPLATE_FIELDS[1]])
    windows=set(groups[TEMPLATE_FIELDS[2]])
    require(default in available and "gfx1030" in available
            and (not linux or "gfx1030" in linux)
            and (not (linux or windows) or linux|windows==available),
            "invalid generated platform target inventory")
    return prefix,{"template_git_blob":git_blob(prefix),"template_size":len(prefix),
                   "trailer_sha256":hashlib.sha256(trailer).hexdigest(),
                   "default_target":default,"suffix":nonce,
                   "target_groups":groups,"libraries_arch_neutral":True}


def source_files(path,approved):
    observed=selector(path)
    require(observed["members"]==approved["members"] and
            observed["build_backend"]=="setuptools.build_meta" and
            observed["build_requires"]==["setuptools>=70.2.0"],
            "selector archive inventory or build backend changed")
    files={}
    with tarfile.open(path,"r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            name=item.name.split("/",1)[1]
            require(item.size<=MAX_CONTROL and name not in files,"invalid selector file")
            with archive.extractfile(item) as stream:
                raw=stream.read(item.size+1)
            expected=approved["members"][item.name]
            require(len(raw)==expected["size"] and hashlib.sha256(raw).hexdigest()==expected["sha256"],
                    "selector file bytes differ")
            files[name]=raw
    return files


def review(files,lookup=upstream_blob):
    static=sorted(n for n in files if n.endswith(".py") and n!=DIST)
    static+=["pyproject.toml"]
    other={"MANIFEST.in","README.md","PKG-INFO","setup.cfg",DIST}
    for name in files:
        require(name in static or name in other or
                re.fullmatch(r"src/rocm\.egg-info/(?:PKG-INFO|SOURCES\.txt|dependency_links\.txt|entry_points\.txt|requires\.txt|top_level\.txt)",name),
                "unexpected selector build input")
    require(files["MANIFEST.in"]==b"","nonempty selector manifest")
    cfg=configparser.ConfigParser(interpolation=None,strict=True)
    cfg.read_string(files["setup.cfg"].decode())
    require(not cfg.defaults() and set(cfg.sections())=={"egg_info"}
            and set(cfg["egg_info"])<={"tag_build","tag_date","tag_svn_revision"}
            and cfg["egg_info"].get("tag_build","")==""
            and cfg["egg_info"].get("tag_date","0")=="0",
            "unexpected generated setup configuration")
    comparisons=[]
    for name in static:
        raw=files[name]
        oid=git_blob(raw)
        try:
            matched=lookup(oid)==raw
        except (HTTPError,OSError,ValueError):
            matched=False
        comparisons.append({"path":name,"git_blob":oid,"matched":matched})
    prefix,record=generated(files[DIST])
    try:
        record["public_template_matched"]=lookup(record["template_git_blob"])==prefix
    except (HTTPError,OSError,ValueError):
        record["public_template_matched"]=False
    gen=lookup(GENERATOR)
    require(git_blob(gen)==GENERATOR,"public packaging generator identity changed")
    # The generator is a comparison reference, not a claimed original
    # build revision. The strict parser above permits only its reviewed
    # version/nonce/template/target/meta assignment shapes.
    return {"static_templates":comparisons,"generated":record,
            "generator_comparison_blob":GENERATOR,
            "status":"STATIC_SOURCE_RECONCILED" if
            all(x["matched"] for x in comparisons) and record["public_template_matched"]
            else "SOURCE_REVIEW_INCOMPLETE"}


def main():
    evidence=read_evidence_json(ROOT/"ci/rocm100-research-observations.json",MAX_CONTROL)
    rows=[r for r in evidence["root_archives"] if r["name"]=="rocm"]
    require(len(rows)==1 and rows[0]["sha256"]==SOURCE_SHA,"unapproved source observation")
    approved=rows[0]
    with tempfile.TemporaryDirectory(prefix="alu-selector-review-") as tmp:
        path,actual=download(approved,Path(tmp),MAX_SOURCE)
        require(actual["sha256"]==SOURCE_SHA and actual["size"]==approved["size"],
                "selector source changed since observed download")
        record=review(source_files(path,approved))
        print(json.dumps({"scope":"public-selector-static-review","source_sha256":SOURCE_SHA,
                          **record,"selector_built":False},sort_keys=True))
    return 0 if record["status"]=="STATIC_SOURCE_RECONCILED" else 2


if __name__=="__main__":
    raise SystemExit(main())
