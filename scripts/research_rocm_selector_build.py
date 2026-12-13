#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Repeat the reviewed selector build in two isolated CPU-only OCI containers.

No source editing, GPU device access, production installation or publication.
Inputs are the exact observed public archive, reconciled source identities,
fixed tool wheels and a digest-pinned base image.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_rocm_selector import (source_files,review,generated,DIST,SOURCE_SHA,
    ROOT,MAX_CONTROL,MAX_SOURCE,download,require)
from qualification_evidence import read_evidence_json
from verify_dependency_wheelhouse import (inspect_wheel,target_environment,
    requirement,active)
from research_rocm_archives import TARGET, SDK_NAMES
from packaging.utils import canonicalize_name

IMAGE="docker.io/library/python@sha256:631acd64e92a5dab57dd4e3bfcb2357b5483647f4eb54bd6a1472a49254214c4"
TOOL_LOCK={
    "packaging==25.0":"29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484",
    "setuptools==84.1.0":"5231689c6ac8156cd155cfb98c3fd6fb252c3e7e9bd3d78b64d3c55f132624c9",
    "wheel==0.46.2":"33ae60725d69eaa249bc1982e739943c23b34b58d51f1cb6253453773aca6e65",
}
EXPECTED_WHEEL="rocm-10.0.0-py3-none-any.whl"
DOCKER="/usr/bin/docker"
BUILD=r'''
import importlib.metadata as md
import os
from pathlib import Path
import shutil
import subprocess
import sys

if (os.getuid()==0 or Path("/dev/kfd").exists() or Path("/dev/dri").exists()
        or Path("/var/run/docker.sock").exists() or
        os.readlink("/proc/self/ns/net")==sys.argv[1]):
    raise RuntimeError("isolated nonroot CPU build required")
if sys.version_info[:2]!=(3,12) or os.uname().machine!="x86_64":
    raise RuntimeError("wrong build environment")
site=Path("/work/site")
subprocess.run([sys.executable,"-I","-m","pip","--isolated","install",
                "--no-index","--no-deps","--only-binary=:all:","--require-hashes",
                "--no-cache-dir","--find-links=/inputs/tools",
                "--target",str(site),"-r","/inputs/tool.lock"],check=True)
sys.path.insert(0,str(site))
for name,version in (("setuptools","84.1.0"),("wheel","0.46.2"),("packaging","25.0")):
    rows=list(md.distributions(path=[str(site)],name=name))
    if len(rows)!=1 or rows[0].version!=version:
        raise RuntimeError("wrong isolated build tool")
os.environ["ROCM_SDK_TARGET_FAMILY"]="gfx1030"
os.environ["ROCM_SDK_VERBOSE"]="0"
shutil.copytree("/inputs/source","/work/source")
os.chdir("/work/source")
from setuptools import build_meta
Path("/work/out").mkdir()
build_meta.build_wheel("/work/out")
'''


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stage(files,inputs):
    source=inputs/"source"
    source.mkdir()
    for name,raw in files.items():
        path=source/name
        require(path.resolve().is_relative_to(source.resolve()),"redirected source")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
        path.chmod(0o644)
    for p in source.rglob("*"):
        if p.is_dir():
            p.chmod(0o755)
    source.chmod(0o755)
    tools=inputs/"tools"
    tools.mkdir(mode=0o755)
    lock=inputs/"tool.lock"
    lock.write_text("".join(k+" --hash=sha256:"+v+"\n" for k,v in sorted(TOOL_LOCK.items())))
    lock.chmod(0o644)
    subprocess.run([sys.executable,"-I","-m","pip","--isolated","download",
                    "--index-url","https://pypi.org/simple","--only-binary=:all:",
                    "--no-deps","--require-hashes","--no-cache-dir","--dest",str(tools),
                    "-r",str(lock)],check=True,timeout=120)
    require(len(list(tools.iterdir()))==len(TOOL_LOCK) and
            {sha(p) for p in tools.iterdir()}==set(TOOL_LOCK.values()),
            "build tool archive inventory differs")
    for p in tools.iterdir():
        p.chmod(0o644)
    inputs.chmod(0o755)


def docker_prefix(config):
    return [DOCKER,"--host=unix:///var/run/docker.sock","--config",str(config)]


def command(prefix,inputs,work):
    # Match the nonroot runner UID/GID so mode-0700 scratch and public
    # tool inputs stay private and the runner can clean the build outputs.
    uid,gid=os.getuid(),os.getgid()
    require(uid>0 and gid>0,"selector research requires a nonroot runner")
    return [*prefix,"run","--rm","--platform=linux/amd64","--network=none",
            "--read-only",f"--user={uid}:{gid}","--cap-drop=ALL",
            "--security-opt=no-new-privileges","--pids-limit=128",
            "--memory=1g","--cpus=2",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=256m",
            "--mount",f"type=bind,src={inputs},dst=/inputs,readonly",
            "--mount",f"type=bind,src={work},dst=/work",
            "--env=HOME=/tmp","--env=TZ=UTC","--env=LC_ALL=C.UTF-8",
            "--env=PYTHONHASHSEED=0","--env=SOURCE_DATE_EPOCH=1700000000",
            "--env=PIP_CONFIG_FILE=/dev/null","--env=PIP_NO_INDEX=1",
            "--env=PIP_DISABLE_PIP_VERSION_CHECK=1","--env=ROCM_SDK_TARGET_FAMILY=gfx1030",
            "--entrypoint=python",IMAGE,"-I","-B","-c",BUILD,
            os.readlink("/proc/self/ns/net")]


def inspect_output(path,files):
    require(path.name==EXPECTED_WHEEL and not path.is_symlink() and path.is_file()
            and 0<path.stat().st_size<=8*1024**2,"unexpected selector output")
    env,tags=target_environment(TARGET)
    digest=sha(path)
    row=inspect_wheel(path,{"size":path.stat().st_size,"sha256":digest,
                           "publisher_evidence_sha256":SOURCE_SHA},env,tags)
    with zipfile.ZipFile(path) as archive:
        expected={n.removeprefix("src/"):raw for n,raw in files.items()
                  if n.startswith("src/rocm_sdk/") and n.endswith(".py")}
        names=set(archive.namelist())
        require({n for n in names if n.endswith(".py")}==set(expected),
                "selector Python source inventory differs")
        require(all(archive.read(n)==raw for n,raw in expected.items()),
                "selector source changed during build")
        require(all(n in expected or n.startswith("rocm-10.0.0.dist-info/") for n in names)
                and not any(n.endswith((".so",".pth",".dll",".exe",".pyc")) for n in names),
                "unexpected non-source selector wheel payload")
    selected={"devel","libraries","device-gfx1030"}
    require(selected<=set(row["extras"]),"missing selector release extras")
    reqs=[requirement(x) for x in row["requirements"]]
    chosen=[r for r in reqs if active(r,env,selected)]
    require({canonicalize_name(r.name) for r in chosen}==set(SDK_NAMES)
            and all(str(r.specifier)=="==10.0.0" for r in chosen),
            "built selector activates unexpected SDK dependencies")
    generic=[r for r in reqs if active(r,env,{"device"})]
    require({canonicalize_name(r.name) for r in generic}==
            {"rocm-sdk-core","rocm-sdk-device-gfx1030"},
            "generic device extra does not select gfx1030")
    row.pop("license_metadata",None)
    return dict(row,selected_extras=sorted(selected),
                selected_dependencies=sorted(str(r) for r in chosen),
                generic_device_dependencies=sorted(str(r) for r in generic))


def main():
    os.umask(0o077)
    observed=read_evidence_json(ROOT/"ci/rocm100-research-observations.json",MAX_CONTROL)
    approved=read_evidence_json(ROOT/"ci/rocm100-selector-review.json",MAX_CONTROL)
    rows=[r for r in observed["root_archives"] if r["name"]=="rocm"]
    require(len(rows)==1 and rows[0]["sha256"]==SOURCE_SHA
            and approved["source_sha256"]==SOURCE_SHA
            and approved["status"]=="STATIC_SOURCE_RECONCILED",
            "unapproved source")
    with tempfile.TemporaryDirectory(prefix="alu-selector-build-") as tmp:
        root=Path(tmp)
        path,actual=download(rows[0],root,MAX_SOURCE)
        require(actual["sha256"]==SOURCE_SHA and actual["size"]==rows[0]["size"],
                "selector archive identity changed")
        files=source_files(path,rows[0])
        result=review(files)
        require(result["status"]=="STATIC_SOURCE_RECONCILED"
                and all(result[k]==approved[k] for k in ("static_templates","generated","generator_comparison_blob")),
                "selector source comparison changed")
        _,gen=generated(files[DIST])
        require(gen["template_git_blob"]=="f76df7993d6a5ccb625924dd23f185789ad7fd02"
                and gen["trailer_sha256"]=="80b30ca2591d1d86f767b13afcdd00fa1bcb14b12099de138fcf36a5c6e900c1",
                "unreviewed generated selector identity")
        inputs=root/"inputs"
        inputs.mkdir()
        stage(files,inputs)
        config=root/"docker-config"
        config.mkdir()
        prefix=docker_prefix(config)
        subprocess.run([*prefix,"pull","--platform=linux/amd64",IMAGE],check=True,timeout=180)
        image=json.loads(subprocess.check_output([*prefix,"image","inspect",IMAGE],timeout=30))[0]
        require(image["Os"]=="linux" and image["Architecture"]=="amd64"
                and any(x.endswith("@"+IMAGE.split("@")[1]) for x in image["RepoDigests"]),
                "pinned OCI image identity mismatch")
        builds=[]
        for i in range(2):
            work=root/("build-"+str(i))
            work.mkdir(mode=0o700)
            subprocess.run(command(prefix,inputs,work),check=True,timeout=180)
            out=work/"out"
            require(out.is_dir() and not out.is_symlink() and len(list(out.iterdir()))==1,
                    "unexpected selector output inventory")
            builds.append(inspect_output(out/EXPECTED_WHEEL,files))
        require(builds[0]==builds[1],"paired selector wheel builds differ")
        print(json.dumps({"scope":"public-selector-paired-cpu-build-research-only",
                          "source_sha256":SOURCE_SHA,"source_review_status":result["status"],
                          "oci_image":IMAGE,"build_tools":TOOL_LOCK,"builds":builds,
                          "byte_identical":True,"production_lock_approved":False,
                          "status":"REPRODUCIBLE_RESEARCH_WHEEL_NOT_APPROVED"},sort_keys=True))
        # No wheel is published or copied out of the disposable research root.
    return 0


if __name__=="__main__":
    raise SystemExit(main())
