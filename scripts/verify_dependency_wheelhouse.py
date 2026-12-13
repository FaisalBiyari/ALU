#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify an independently approved concrete ROCm dependency wheelhouse offline.

No resolution, installation, imports from wheels, network or metadata edits.
A metadata closure/SBOM is not a native ABI, security or license clearance.
"""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tomllib
from urllib.parse import quote
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from qualification_evidence import read_evidence_json, SHA256
from lds_host import HOST_COMMIT
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, compatible_tags, parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

SOURCE_BLOBS={
    "setup.py":"329b7e66455d00e96c718f481a4b129dce2767c6",
    "requirements/common.txt":"56c809f305c1e2070fe7cdf5d22f48f36596ebf0",
    "requirements/rocm.txt":"a36e798ab072a7d9603b9e9891f8f1f1b8f41f60",
    "requirements/build/rock.txt":"932057f117378ec0d620e722c250530b2a72a2e1",
    "requirements/build/rust.txt":"93dba7b37817a8e2e7907139267bdfa8e75ef222",
    "pyproject.toml":"d4fb41e20aed87187ea7d8f14b736ab6124fd311",
}
STACK={"torch","torchvision","torchaudio","triton","rocm"}
DEVICE_EXTRA={"torch","torchvision","rocm"}
SDK={"rocm-sdk-core","rocm-sdk-libraries","rocm-sdk-devel","rocm-sdk-device-gfx1030"}
EXCLUDED={"vllm","alu-attn","alu-qwen3827"}
MAX_WHEEL=8*1024**3
MAX_EXPANSION=32*1024**3
MAX_CONTROL=16*1024**2
WHEEL_NAME=re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+!-]*\.whl")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(value):
    require(isinstance(value,str) and SHA256.fullmatch(value),"expected approved SHA-256")
    return value


def requirement(value):
    require(isinstance(value,str) and len(value)<=4096,"invalid dependency requirement")
    req=Requirement(value)
    require(req.url is None,"direct dependency URLs are not allowed")
    require(canonicalize_name(req.name) not in EXCLUDED,"unexpected host or ALU dependency")
    return req


def exact_version(value):
    require(isinstance(value,str) and str(Version(value))==value,"noncanonical version")
    return Version(value)


def target_environment(target):
    require(isinstance(target,dict) and set(target)=={
        "python_full_version","glibc_minor","platform_release","platform_version"},
        "invalid target environment")
    python=exact_version(target["python_full_version"])
    require(len(python.release)==3 and python.release[:2]==(3,12)
            and not python.is_prerelease and python.local is None,"target must be CPython 3.12")
    minor=target["glibc_minor"]
    require(type(minor) is int and 17<=minor<=100,"explicit glibc 2.x minor required")
    require(all(isinstance(target[k],str) and len(target[k])<=256
                for k in ("platform_release","platform_version")),"invalid kernel marker fields")
    env={"implementation_name":"cpython","implementation_version":str(python),
         "os_name":"posix","platform_machine":"x86_64","platform_python_implementation":"CPython",
         "platform_release":target["platform_release"],"platform_system":"Linux",
         "platform_version":target["platform_version"],"python_full_version":str(python),
         "python_version":"3.12","sys_platform":"linux","extra":""}
    platforms=["linux_x86_64"]+[f"manylinux_2_{i}_x86_64" for i in range(minor,4,-1)]
    platforms+=["manylinux2014_x86_64","manylinux2010_x86_64","manylinux1_x86_64"]
    tags=set(cpython_tags((3,12),abis=["cp312"],platforms=platforms))
    tags.update(compatible_tags((3,12),interpreter="cp312",platforms=platforms))
    return env,tags


def source_inputs(root):
    root=Path(root).resolve(strict=True)
    result={}
    for name,expected in SOURCE_BLOBS.items():
        path=root/name
        require(path.is_file() and path.resolve()==path,"missing or redirected upstream source")
        raw=path.read_bytes()
        require(len(raw)<=1024**2 and
                hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==expected,
                "unreviewed upstream requirement source: "+name)
        result[name]=raw
    return result


def parse_requirement_lines(raw, ignored=()):
    out=[]
    for line in raw.decode("utf-8").splitlines():
        value=line.split("#",1)[0].strip()
        if not value or value in ignored:
            continue
        require(not value.startswith("-"),"unreviewed upstream requirements option")
        out.append(requirement(value))
    return out


def reviewed_roots(plan,source):
    require(isinstance(plan,dict) and set(plan)=={
        "schema","host_commit","target","stack","additional_roots"}
        and type(plan["schema"]) is int and plan["schema"]==1
        and plan["host_commit"]==HOST_COMMIT
        and isinstance(plan["stack"],dict) and set(plan["stack"])==STACK
        and isinstance(plan["additional_roots"],list),"invalid dependency plan")
    env,tags=target_environment(plan["target"])
    stack={k:exact_version(v) for k,v in plan["stack"].items()}
    require(str(stack["rocm"])=="10.0.0"
            and all(stack[k].local is not None and stack[k].local.endswith("rocm10.0.0")
                    for k in ("torch","torchvision","torchaudio","triton")),
            "this reviewed stack scope is ROCm 10.0.0 only")
    common=parse_requirement_lines(source["requirements/common.txt"])
    runtime=parse_requirement_lines(source["requirements/rocm.txt"],("-r common.txt",))
    rock=parse_requirement_lines(source["requirements/build/rock.txt"],(
        "-r ../common.txt","--extra-index-url https://repo.amd.com/rocm/whl-multi-arch/"))
    rust=parse_requirement_lines(source["requirements/build/rust.txt"])
    build=[requirement(s) for s in tomllib.loads(source["pyproject.toml"].decode())["build-system"]["requires"]]
    # The reviewed ALU builder deliberately uses a prepared ROCm stack and
    # no build isolation. Replace only the upstream generic/older stack pins,
    # not the remaining version constraints or runtime dependency metadata.
    roots=common+runtime+[r for r in rock+rust+build if canonicalize_name(r.name) not in STACK]
    roots += [requirement(k+("[devel,device-gfx1030,libraries]" if k=="rocm" else
                              "[device-gfx1030]" if k in DEVICE_EXTRA else "")+"=="+str(v))
              for k,v in sorted(stack.items())]
    roots += [requirement(k+"==10.0.0") for k in sorted(SDK)]
    roots += [requirement("pip"),requirement("pybind11")]
    roots += [requirement(s) for s in plan["additional_roots"]]
    return roots,env,tags


def read_header(archive,name):
    require(archive.getinfo(name).file_size<=MAX_CONTROL,"wheel metadata exceeds bound")
    return BytesParser().parsebytes(archive.read(name))


def one_header(message,name,required=True):
    values=message.get_all(name,[])
    require(len(values)==1 or (not required and not values),"missing or repeated "+name)
    return str(values[0]) if values else None


def inspect_wheel(path,row,env,tags,*,host=False):
    name,version,_,file_tags=parse_wheel_filename(path.name)
    require(bool(file_tags&tags) and (name=="vllm" if host else name not in EXCLUDED),
            "wheel incompatible with target or role")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        before=os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_size==row["size"],
                "wheel size or file type mismatch")
        require(hashlib.file_digest(stream,"sha256").hexdigest()==row["sha256"],
                "wheel SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            infos=archive.infolist()
            require(len(infos)<=200000 and sum(x.file_size for x in infos)<=MAX_EXPANSION,
                    "wheel expansion exceeds bound")
            seen=set()
            for item in infos:
                n=item.filename
                mode=stat.S_IFMT(item.external_attr>>16)
                require(n not in seen and not n.startswith("/") and "\\" not in n
                        and all(x not in ("",".","..") for x in n.rstrip("/").split("/"))
                        and mode in (0,stat.S_IFREG,stat.S_IFDIR) and not item.flag_bits&1,
                        "unsafe or duplicate wheel member")
                seen.add(n)
            names={x.filename for x in infos if not x.is_dir()}
            records=[n for n in names if n.endswith(".dist-info/RECORD")]
            require(len(records)==1,"unexpected wheel RECORD inventory")
            record=records[0]
            prefix=record.removesuffix("RECORD")
            require(prefix.count("/")==1 and prefix.endswith(".dist-info/")
                    and prefix+"METADATA" in names and prefix+"WHEEL" in names,
                    "invalid wheel metadata paths")
            stem=prefix.removesuffix(".dist-info/")
            dname,dversion=stem.rsplit("-",1)
            require(canonicalize_name(dname)==name and Version(dversion)==version,
                    "wheel dist-info identity mismatch")
            require(archive.getinfo(record).file_size<=MAX_CONTROL,"wheel RECORD exceeds bound")
            rows={}
            for r in csv.reader(io.StringIO(archive.read(record).decode("utf-8"))):
                require(len(r)==3 and r[0] not in rows,"invalid or duplicate RECORD row")
                rows[r[0]]=r[1:]
            sigs={record+".jws",record+".p7s"}&names
            require(set(rows)==names-sigs and rows[record]==["",""],"incomplete wheel RECORD")
            for n,(hashvalue,size) in rows.items():
                if n==record:
                    continue
                algo,sep,expected=hashvalue.partition("=")
                require(sep=="=" and algo in ("sha256","sha384","sha512"),"unsupported RECORD hash")
                with archive.open(n) as member:
                    hashed=hashlib.file_digest(member,algo)
                actual=base64.urlsafe_b64encode(hashed.digest()).decode().rstrip("=")
                require(actual==expected and str(archive.getinfo(n).file_size)==size,
                        "wheel RECORD mismatch")
            meta=read_header(archive,prefix+"METADATA")
            require(canonicalize_name(one_header(meta,"Name"))==name
                    and Version(one_header(meta,"Version"))==version,"wheel metadata identity mismatch")
            wheel=read_header(archive,prefix+"WHEEL")
            require(one_header(wheel,"Wheel-Version").split(".")[0]=="1","unsupported wheel version")
            tag_values=set()
            for value in wheel.get_all("Tag",[]):
                tag_values.update(parse_tag(value))
            require(tag_values==file_tags,"wheel filename and internal tags differ")
            requires_python=one_header(meta,"Requires-Python",False)
            require(requires_python is None or SpecifierSet(requires_python).contains(
                env["python_full_version"],prereleases=True),"wheel Python requirement mismatch")
            extras=[canonicalize_name(x) for x in meta.get_all("Provides-Extra",[])]
            require(len(extras)==len(set(extras)),"duplicate wheel extra")
            requirements=[str(requirement(x)) for x in meta.get_all("Requires-Dist",[])]
            licenses=[n for n in names if n.startswith(prefix) and
                      (n.startswith(prefix+"licenses/") or
                       Path(n).name.lower().startswith(("license","copying","notice")))]
            license_expression=one_header(meta,"License-Expression",False)
            license_text=one_header(meta,"License",False)
        after=os.fstat(stream.fileno())
        require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
                (after.st_size,after.st_mtime_ns,after.st_ctime_ns),"wheel changed during inspection")
    return {"name":name,"version":str(version),"filename":path.name,"sha256":row["sha256"],
            "size":row["size"],"publisher_evidence_sha256":row["publisher_evidence_sha256"],
            "requirements":requirements,"extras":sorted(extras),"requires_python":requires_python,
            "license_expression":license_expression,"license_metadata":license_text,
            "license_file_count":len(licenses),"signature_members":len(sigs)}


def active(req,env,extras):
    return req.marker is None or any(req.marker.evaluate({**env,"extra":extra})
                                      for extra in {""}|set(extras))


def verify_closure(rows,roots,env,*,with_extras=False):
    by_name={r["name"]:r for r in rows}
    require(len(by_name)==len(rows),"duplicate distribution in wheelhouse")
    selected={}
    edges={}
    pending=[]
    root_names=set()

    def visit(req,source):
        name=canonicalize_name(req.name)
        require(name in by_name,"missing dependency: "+name)
        row=by_name[name]
        require(req.specifier.contains(row["version"],prereleases=True),
                "unsatisfied dependency constraint: "+str(req))
        # Exact local-version pins must not accept a different local build.
        extras={canonicalize_name(x) for x in req.extras}
        require(extras<=set(row["extras"]),"missing requested extra: "+name)
        if source is None:
            root_names.add(name)
        else:
            edges.setdefault(source,set()).add(name)
        if name not in selected or not extras<=selected[name]:
            selected.setdefault(name,set()).update(extras)
            pending.append(name)

    for req in roots:
        if active(req,env,()):
            visit(req,None)
    while pending:
        name=pending.pop()
        row=by_name[name]
        for raw in row["requirements"]:
            req=requirement(raw)
            if active(req,env,selected[name]):
                visit(req,name)
    require(set(selected)==set(by_name),"unreferenced wheels in approved inventory")
    result=sorted(root_names),{n:sorted(edges.get(n,set())) for n in sorted(by_name)}
    if with_extras:
        return (*result,{n:sorted(selected[n]) for n in sorted(selected)})
    return result


def validate_inventory(manifest,plan_sha):
    require(isinstance(manifest,dict) and set(manifest)=={"schema","plan_sha256","wheels"}
            and type(manifest["schema"]) is int and manifest["schema"]==1
            and manifest["plan_sha256"]==plan_sha
            and isinstance(manifest["wheels"],list) and 0<len(manifest["wheels"])<=2048,
            "invalid wheel inventory")
    names=set()
    for row in manifest["wheels"]:
        require(isinstance(row,dict) and set(row)=={"filename","size","sha256","publisher_evidence_sha256"}
                and isinstance(row["filename"],str) and WHEEL_NAME.fullmatch(row["filename"])
                and row["filename"] not in names and type(row["size"]) is int
                and 0<row["size"]<=MAX_WHEEL,"invalid wheel inventory entry")
        digest(row["sha256"])
        digest(row["publisher_evidence_sha256"])
        names.add(row["filename"])
    return manifest["wheels"]


def wheelhouse_report(plan_path,plan_sha,manifest_path,manifest_sha,source,wheelhouse):
    digest(plan_sha)
    digest(manifest_sha)
    plan=read_evidence_json(plan_path,MAX_CONTROL,sha256=plan_sha,label="dependency plan")
    inputs=source_inputs(source)
    roots,env,tags=reviewed_roots(plan,inputs)
    manifest=read_evidence_json(manifest_path,MAX_CONTROL,sha256=manifest_sha,label="wheel inventory")
    inventory=validate_inventory(manifest,plan_sha)
    directory=Path(wheelhouse).resolve(strict=True)
    require(directory.is_dir() and {p.name for p in directory.iterdir()}==
            {r["filename"] for r in inventory},"wheelhouse inventory differs")
    rows=[inspect_wheel(directory/r["filename"],r,env,tags) for r in inventory]
    rows.sort(key=lambda r:r["name"])
    root_names,edges,extras=verify_closure(rows,roots,env,with_extras=True)
    return {"schema":2,"status":"metadata-closure-only","plan_sha256":plan_sha,
            "inventory_sha256":manifest_sha,"host_commit":HOST_COMMIT,
            "target":plan["target"],"source_sha256":{k:hashlib.sha256(v).hexdigest() for k,v in inputs.items()},
            "roots":[str(r) for r in roots],"root_names":root_names,"dependencies":edges,
            "selected_extras":extras,"wheels":rows}


def lock_text(report):
    """Preserve every selected extra; explicit leaf pins alone do not request it."""
    extras=report["selected_extras"]
    rows=report["wheels"]
    require(set(extras)=={r["name"] for r in rows},"missing selected extras inventory")
    result=[]
    for row in sorted(rows,key=lambda r:r["name"]):
        name=row["name"]
        wanted=extras[name]
        require(isinstance(wanted,list) and all(isinstance(x,str) for x in wanted)
                and wanted==sorted(set(wanted)) and set(wanted)<=set(row["extras"]),
                "invalid selected lock extras")
        suffix="["+",".join(wanted)+"]" if wanted else ""
        req=requirement(name+suffix+"=="+row["version"])
        require(canonicalize_name(req.name)==name and req.extras==set(wanted),
                "invalid selected lock requirement")
        result.append(f'{req} --hash=sha256:{digest(row["sha256"])}')
    return "\n".join(result)+"\n"


def sbom(report):
    refs={r["name"]:"pkg:pypi/"+r["name"]+"@"+quote(r["version"],safe="") for r in report["wheels"]}
    root="alu-rocm-dependency-wheelhouse"
    components=[]
    for row in report["wheels"]:
        # License metadata is supplier-claimed; record it as a property, not
        # as a concluded SPDX license or a redistribution authorization.
        props=[{"name":"alu:publisher-evidence-sha256","value":row["publisher_evidence_sha256"]},
               {"name":"alu:license-file-count","value":str(row["license_file_count"])}]
        if row["license_expression"]:
            props.append({"name":"alu:claimed-license-expression","value":row["license_expression"]})
        components.append({"type":"library","name":row["name"],"version":row["version"],
                           "bom-ref":refs[row["name"]],"purl":refs[row["name"]],
                           "hashes":[{"alg":"SHA-256","content":row["sha256"]}],"properties":props})
    return {"bomFormat":"CycloneDX","specVersion":"1.6","version":1,
            "metadata":{"component":{"type":"application","name":root,"bom-ref":root,
                                      "version":report["host_commit"]}},
            "components":components,"dependencies":[{"ref":root,"dependsOn":[refs[n] for n in report["root_names"]]}]+
            [{"ref":refs[n],"dependsOn":[refs[x] for x in edges]}
             for n,edges in report["dependencies"].items()]}


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","inventory","upstream-source","wheelhouse","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--inventory-sha256",required=True)
    a=parser.parse_args()
    report=wheelhouse_report(a.plan,a.plan_sha256,a.inventory,a.inventory_sha256,a.upstream_source,a.wheelhouse)
    a.output_dir.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name,value in (("closure.json",report),("wheelhouse.cdx.json",sbom(report))):
        with (a.output_dir/name).open("x",encoding="utf-8") as f:
            json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    with (a.output_dir/"requirements.lock").open("x",encoding="utf-8") as f:
        f.write(lock_text(report))
    print(f'Verified {len(report["wheels"])} wheel archives and metadata closure; separate release/security/ABI review required.')


if __name__=="__main__":
    main()
