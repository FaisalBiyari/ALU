#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Screen public exact dependency identities against OSV, not a release clearance."""
import argparse
import json
from pathlib import Path
import re
import sys
import tomllib
from urllib.request import HTTPRedirectHandler, Request, build_opener
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from verify_dependency_wheelhouse import (source_inputs,parse_requirement_lines,
    requirement,target_environment,active,STACK)
from packaging.utils import canonicalize_name
from packaging.version import Version

OSV="https://api.osv.dev/v1/querybatch"
MAX_RESPONSE=8*1024**2


def require(ok,message):
    if not ok:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("OSV redirect rejected")


def osv_query(queries):
    request=Request(OSV,data=json.dumps({"queries":queries}).encode(),method="POST",
                    headers={"Content-Type":"application/json","User-Agent":"ALU-dependency-screen/1"})
    with build_opener(NoRedirect()).open(request,timeout=60) as response:
        require(response.geturl()==OSV and response.status==200,"unexpected OSV response")
        raw=response.read(MAX_RESPONSE+1)
    require(len(raw)<=MAX_RESPONSE,"OSV response exceeds bound")
    return json.loads(raw)


def screen(identities,request=osv_query):
    queries=[{"package":{"ecosystem":"PyPI","name":name},"version":version}
             for name,version in identities]
    result={}
    for start in range(0,len(queries),50):
        batch=queries[start:start+50]
        rows=identities[start:start+50]
        found={pair:set() for pair in rows}
        tokens={pair:set() for pair in rows}
        for _ in range(20):
            response=request(batch)
            require(isinstance(response,dict) and isinstance(response.get("results"),list)
                    and len(response["results"])==len(batch),"incomplete OSV result inventory")
            next_queries=[]
            next_rows=[]
            for q,pair,item in zip(batch,rows,response["results"],strict=True):
                require(isinstance(item,dict) and set(item)<={"vulns","next_page_token"},
                        "unexpected OSV result")
                vulns=item.get("vulns",[])
                require(isinstance(vulns,list),"invalid OSV advisories")
                for vuln in vulns:
                    require(isinstance(vuln,dict) and isinstance(vuln.get("id"),str)
                            and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",vuln["id"]),
                            "invalid advisory identity")
                    found[pair].add(vuln["id"])
                token=item.get("next_page_token")
                if token is not None:
                    require(isinstance(token,str) and 0<len(token)<=4096 and token not in tokens[pair],
                            "invalid or repeated OSV page token")
                    tokens[pair].add(token)
                    next_queries.append(dict(q,page_token=token))
                    next_rows.append(pair)
            if not next_queries:
                break
            batch,rows=next_queries,next_rows
        else:
            raise ValueError("OSV page limit exceeded")
        result.update({k:sorted(v) for k,v in found.items()})
    return result


def cpu_lock(content):
    result=set()
    names=set()
    for line in content.splitlines():
        line=line.strip()
        if not line or line.startswith("#"):
            continue
        match=re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9.+!-]+) --hash=sha256:([a-f0-9]{64})",line)
        require(match is not None,"invalid exact hashed CPU pin")
        name=canonicalize_name(match[1])
        require(name not in names,"duplicate CPU lock name")
        names.add(name)
        result.add((name,str(Version(match[2]))))
    require(bool(result),"empty CPU lock")
    return result


def public_pins(source):
    env,_=target_environment({"python_full_version":"3.12.16","glibc_minor":39,
                              "platform_release":"","platform_version":""})
    common=parse_requirement_lines(source["requirements/common.txt"])
    rocm=parse_requirement_lines(source["requirements/rocm.txt"],("-r common.txt",))
    rock=parse_requirement_lines(source["requirements/build/rock.txt"],(
        "-r ../common.txt","--extra-index-url https://repo.amd.com/rocm/whl-multi-arch/"))
    rust=parse_requirement_lines(source["requirements/build/rust.txt"])
    build=[requirement(s) for s in tomllib.loads(source["pyproject.toml"].decode())["build-system"]["requires"]]
    roots=common+rocm+[r for r in rock+rust+build if canonicalize_name(r.name) not in STACK]
    roots=[r for r in roots if active(r,env,())]
    pinned=set()
    unresolved=set()
    for r in roots:
        n=canonicalize_name(r.name)
        specs=list(r.specifier)
        if len(specs)==1 and specs[0].operator=="==" and "*" not in specs[0].version:
            pinned.add((n,str(Version(specs[0].version))))
        else:
            unresolved.add(n)
    unresolved-= {n for n,_ in pinned}
    cpu_pins=cpu_lock((ROOT/"ci/cpu-requirements.txt").read_text())
    torch=cpu_lock((ROOT/"ci/cpu-torch-requirements.txt").read_text())
    require(len(torch)==1 and next(iter(torch))[0]=="torch","CPU torch lock changed")
    require(not ({n for n,_ in cpu_pins}&{n for n,_ in torch}),"duplicate CPU lock names")
    workflow=(ROOT/".github/workflows/cpu.yml").read_text()
    scm=re.findall(r"'setuptools-scm==([^\s']+) --hash=sha256:[a-f0-9]{64}'",workflow)
    require(len(scm)==1,"CPU SCM workflow pin changed")
    require("setuptools-scm" not in {n for n,_ in cpu_pins|torch},"duplicate CPU SCM pin")
    cpu_pins.update(torch)
    cpu_pins.add(("setuptools-scm",str(Version(scm[0]))))
    return sorted(cpu_pins),sorted(pinned),sorted(unresolved)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source",type=Path,required=True)
    a=parser.parse_args()
    source=source_inputs(a.upstream_source)
    cpu,upstream,unresolved=public_pins(source)
    # Also query public base versions of local builds. This is a conservative
    # comparison, not proof that the actual vendor binary is covered by OSV.
    all_pins=set(cpu+upstream)
    all_pins.update((name,Version(version).public) for name,version in list(all_pins)
                    if Version(version).local is not None)
    result=screen(sorted(all_pins))
    rows=[{"name":name,"version":version,"advisories":advisories}
          for (name,version),advisories in sorted(result.items()) if advisories]
    print(json.dumps({"scope":"public-exact-root-and-cpu-test-identity-screen",
                      "time_utc":datetime.now(timezone.utc).isoformat(),
                      "source_files_verified":len(source),
                      "cpu_pins":len(cpu),"upstream_exact_pins":len(upstream),
                      "unresolved_upstream_names":len(unresolved),"queries":len(all_pins),
                      "matches":rows,"status":"review-required" if rows else "no-selected-matches"},
                     sort_keys=True))
    return 1 if rows else 0


if __name__=="__main__":
    raise SystemExit(main())
