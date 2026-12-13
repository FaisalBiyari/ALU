#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read public AMD ROCm 10.0.0 root archives; never install or execute them.

Research only. Publisher-index identity, downloaded bytes and internal RECORD
are separate evidence. No production lock or dependency substitution.
"""
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import time
import tomllib
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_dependency_wheelhouse import (inspect_wheel, target_environment, requirement,
    one_header, require)
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

HOST="stable.repo.amd.com"
CORE="https://"+HOST+"/rocm/core/whl-next/"
FRAMEWORK="https://"+HOST+"/rocm/pytorch/whl-next/"
MAX_INDEX=8*1024**2
MAX_ARCHIVE=1024**3
MAX_SOURCE=16*1024**2
MAX_UNPACKED_SOURCE=64*1024**2
SHA=re.compile(r"[a-f0-9]{64}")
SAFE_PART=re.compile(r"[A-Za-z0-9_.+-]+")
TARGET={"python_full_version":"3.12.16","glibc_minor":39,
        "platform_release":"","platform_version":""}
PINS={
    "torch":["2.13.0+rocm10.0.0"],
    "torchvision":["0.28.0+rocm10.0.0"],
    "torchaudio":["2.11.0+rocm10.0.0","2.11.0.2+rocm10.0.0"],
    "triton":["3.8.0+git4cff872c.rocm10.0.0","3.8.0+git669b31ac.rocm10.0.0"],
}
SDK_NAMES=("rocm-sdk-core","rocm-sdk-libraries","rocm-sdk-devel","rocm-sdk-device-gfx1030")
DEVICE_NAMES=("amd-torch-device-gfx1030","amd-torchvision-device-gfx1030")


def url_parts(url):
    p=urlsplit(url)
    require(p.scheme=="https" and p.netloc==HOST and not p.query
            and not any(ord(c)<33 or ord(c)>126 for c in url)
            and "\\" not in url and p.path.startswith("/rocm/"),
            "unexpected AMD publisher URL")
    return p


class Redirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        url_parts(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def request(url):
    url_parts(url)
    return build_opener(ProxyHandler({}),Redirect()).open(
        Request(url,headers={"User-Agent":"ALU-rocm-research/1","Accept-Encoding":"identity"}),
        timeout=45)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            row=dict(attrs)
            require(len(row)==len(attrs),"duplicate index attributes")
            if row.get("href"):
                self.anchors.append(row)


def parse_index(data,base,package,versions,tags):
    parser=Links()
    parser.feed(data.decode("utf-8"))
    rows={}
    for anchor in parser.anchors:
        url=urljoin(base,anchor["href"])
        p=urlsplit(url)
        name=unquote(p.path.rsplit("/",1)[-1])
        try:
            if package=="rocm" and name=="rocm-10.0.0.tar.gz":
                version="10.0.0"
            elif name.endswith(".whl"):
                n,v,_,found_tags=parse_wheel_filename(name)
                if n!=package or not (found_tags&tags):
                    continue
                version=str(v)
            else:
                continue
        except ValueError:
            continue
        if version not in versions or "data-yanked" in anchor:
            continue
        url_parts(url)
        require(SAFE_PART.fullmatch(name),"unsafe publisher filename")
        if anchor.get("data-requires-python"):
            require(SpecifierSet(anchor["data-requires-python"]).contains(TARGET["python_full_version"]),
                    "publisher Python requirement incompatible")
        digest=p.fragment.removeprefix("sha256=") if p.fragment.startswith("sha256=") else None
        require(not p.fragment or (digest and SHA.fullmatch(digest)),"invalid publisher hash fragment")
        row={"name":package,"version":version,"filename":name,
             "url":urlunsplit(p._replace(fragment="")),"index_sha256":digest,
             "index_document_sha256":hashlib.sha256(data).hexdigest()}
        require(name not in rows or rows[name]==row,"ambiguous publisher filename")
        rows[name]=row
    return sorted(rows.values(),key=lambda x:x["filename"])


def index(package,versions,tags):
    base=(CORE if package=="rocm" or package.startswith("rocm-") else FRAMEWORK)+package+"/"
    with request(base) as response:
        final=response.geturl()
        url_parts(final)
        raw=response.read(MAX_INDEX+1)
    require(len(raw)<=MAX_INDEX,"index exceeds bound")
    return parse_index(raw,final,package,versions,tags)


def download(row,directory,limit):
    path=directory/row["filename"]
    total=0
    hasher=hashlib.sha256()
    deadline=time.monotonic()+240
    with request(row["url"]) as response,path.open("xb") as out:
        final=url_parts(response.geturl())
        require(unquote(final.path.rsplit("/",1)[-1])==path.name
                and response.headers.get("Content-Encoding","identity")=="identity",
                "download identity changed")
        size=response.headers.get("Content-Length")
        if size is not None:
            size=int(size)
            require(0<size<=limit,"download exceeds bound")
        while True:
            require(time.monotonic()<deadline,"download deadline exceeded")
            block=response.read(min(1024**2,limit-total+1))
            if not block:
                break
            total+=len(block)
            require(total<=limit,"download exceeds bound")
            out.write(block)
            hasher.update(block)
        require(total>0 and (size is None or size==total),"incomplete download")
    digest=hasher.hexdigest()
    require(row["index_sha256"] in (None,digest),"publisher hash mismatch")
    return path,dict(row,size=total,sha256=digest,
                     publisher_hash_matched=row["index_sha256"] is not None)


def selector(path):
    """Inert source inventory, generated metadata and build-input declarations."""
    members={}
    text_files={}
    total=0
    with tarfile.open(path,"r|gz") as archive:
        for member in archive:
            name=member.name.rstrip("/")
            parts=name.split("/")
            require(len(members)<4096 and all(SAFE_PART.fullmatch(p) and p not in (".","..") for p in parts)
                    and parts[0]=="rocm-10.0.0" and name not in members
                    and (member.isfile() or member.isdir()),"unsafe selector member")
            require(0<=member.size<=MAX_UNPACKED_SOURCE-total,"selector expansion exceeds bound")
            total+=member.size
            if member.isdir():
                members[name]=None
                continue
            with archive.extractfile(member) as stream:
                raw=stream.read(member.size+1)
            require(len(raw)==member.size,"truncated selector member")
            rel="/".join(parts[1:])
            members[name]={"size":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
                           "git_blob":hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()}
            if rel in ("PKG-INFO","pyproject.toml","setup.cfg","setup.py") or rel.endswith(".py"):
                require(len(raw)<=2*1024**2,"selector control exceeds bound")
                text_files[rel]=raw
    meta=BytesParser().parsebytes(text_files["PKG-INFO"])
    require(one_header(meta,"Name")=="rocm" and one_header(meta,"Version")=="10.0.0",
            "unexpected selector source metadata")
    build=tomllib.loads(text_files["pyproject.toml"].decode())["build-system"]
    require(isinstance(build.get("requires"),list) and isinstance(build.get("build-backend"),str),
            "invalid selector build declarations")
    # Only public source identities and declared dependencies, not executable
    # source or arbitrary package description text, are included in the log.
    return {"members":members,"unpacked_bytes":total,
            "build_backend":build["build-backend"],
            "build_requires":[str(requirement(r)) for r in build["requires"]],
            "requires_dist":[str(requirement(r)) for r in meta.get_all("Requires-Dist",[])],
            "provides_extra":sorted(canonicalize_name(x) for x in meta.get_all("Provides-Extra",[])),
            "python_source_files":sorted(k for k in text_files if k.endswith(".py")),
            "status":"SOURCE_INSPECTED_NOT_BUILT"}


def inspect(row,root,env,tags):
    directory=Path(tempfile.mkdtemp(dir=root))
    try:
        src=row["name"]=="rocm"
        path,observed=download(row,directory,MAX_SOURCE if src else MAX_ARCHIVE)
        if src:
            return {**observed,**selector(path)}
        result=inspect_wheel(path,dict(observed,publisher_evidence_sha256=row["index_document_sha256"]),env,tags)
        require(result["name"]==row["name"] and result["version"]==row["version"],
                "wheel package identity mismatch")
        # Supplier's free-form license metadata is not needed in a public log.
        result.pop("license_metadata",None)
        return {**observed,**result,"status":"ARCHIVE_RECORD_VERIFIED"}
    except Exception as exc:
        return {**row,"status":"INSPECTION_BLOCKED","error_class":type(exc).__name__}
    finally:
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()


def matrix(rows,env):
    """Evaluate actual root-to-root edges only, not transitive closure."""
    by={(r["name"],r["version"]):r for r in rows if r["status"]=="ARCHIVE_RECORD_VERIFIED"}
    result=[]
    for audio in PINS["torchaudio"]:
        for triton in PINS["triton"]:
            versions={"torch":PINS["torch"][0],"torchvision":PINS["torchvision"][0],
                      "torchaudio":audio,"triton":triton,"rocm":"10.0.0"}
            missing=[n for n,v in versions.items() if n!="rocm" and (n,v) not in by]
            failures=[]
            edges=[]
            for n,v in versions.items():
                row=by.get((n,v))
                if not row:
                    continue
                extras=["","device-gfx1030"] if n in ("torch","torchvision") else [""]
                for value in row["requirements"]:
                    req=requirement(value)
                    target=canonicalize_name(req.name)
                    if target not in versions or (req.marker is not None and
                            not any(req.marker.evaluate(dict(env,extra=x)) for x in extras)):
                        continue
                    edges.append({"from":n,"requirement":str(req)})
                    if not req.specifier.contains(versions[target],prereleases=True):
                        failures.append({"from":n,"requirement":str(req),"selected":versions[target]})
            result.append({"torchaudio":audio,"triton":triton,"missing":missing,"conflicts":failures,
                           "root_edges":edges,"status":"INCOMPLETE" if missing else
                           "ROOT_CONFLICT" if failures else "ROOT_EDGES_COMPATIBLE"})
    return result


def main():
    os.umask(0o077)
    env,tags=target_environment(TARGET)
    requested={**PINS,"rocm":["10.0.0"]}
    supplemental={**dict.fromkeys(SDK_NAMES,["10.0.0"]),
                  DEVICE_NAMES[0]:PINS["torch"],DEVICE_NAMES[1]:PINS["torchvision"],
                  "rocm-bootstrap":["0.1.0","0.2.0","0.3.0"]}
    listed=[]
    missing=[]
    for name,versions in {**requested,**supplemental}.items():
        try:
            rows=index(name,versions,tags)
            listed.extend(rows)
            for version in versions:
                if not any(r["version"]==version for r in rows):
                    missing.append({"name":name,"version":version,"status":"NOT_LISTED"})
        except Exception as exc:
            missing.append({"name":name,"status":"INDEX_BLOCKED","error_class":type(exc).__name__})
    # Seven exact root/source candidates. Large device packages are only
    # cataloged in this pass; do not exhaust a hosted runner's disk budget.
    roots=[r for r in listed if r["name"] in requested]
    require(len(roots)<=12,"ambiguous root archive inventory")
    with tempfile.TemporaryDirectory(prefix="alu-amd-research-") as tmp:
        with ThreadPoolExecutor(max_workers=3) as pool:
            observed=list(pool.map(lambda r:inspect(r,tmp,env,tags),roots))
    report={"schema":1,"scope":"public-amd-root-archive-research-only",
            "root_archives":observed,"supplemental_index_rows":[r for r in listed if r["name"] in supplemental],
            "missing_or_blocked":missing,"root_matrix":matrix(observed,env),
            "selector_built":False,"production_lock_approved":False}
    print(json.dumps(report,sort_keys=True,ensure_ascii=True))
    complete=all(any(r["name"]==n and r["version"]==v and r["status"] in
                    ("ARCHIVE_RECORD_VERIFIED","SOURCE_INSPECTED_NOT_BUILT") for r in observed)
                 for n,versions in requested.items() for v in versions)
    return 0 if complete else 2


if __name__=="__main__":
    raise SystemExit(main())
