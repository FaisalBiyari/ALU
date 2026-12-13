#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify a privately signed candidate evidence envelope. Never publishes.

A signature authenticates the approved manifest, not the truth of its raw
physical reports. The owner and independent reviewers must first assess
all gate evidence. This tool verifies integrity, scope and consistency.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from qualification_evidence import (read_evidence_json,unique_object,finite_float,
    reject_constant,SHA256)
from check_public_release_privacy import ENV
from verify_dependency_wheelhouse import (wheelhouse_report,sbom,source_inputs,
    reviewed_roots,inspect_wheel,verify_closure,requirement)
from alu_build_manifest import input_digests,native_identity,stage_inputs
from alu_wheel_contract import verify_wheel,version_at
from alu_native_contract import verify_native_archive
from lds_host import HOST_COMMIT
from rocm_host import verify_stock_preimages,verify_wheel as verify_variant
from packaging.version import Version

OID=re.compile(r"[a-f0-9]{40}")
PART=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*")
MAX_CONTROL=16*1024**2
MAX_FILE=8*1024**3
GATES=("cpu-ci","source-provenance","licensing","privacy","dependency-security",
       "native-build","native-abi","model-numerics","collective-safety",
       "serving-security","performance","independent-install","rollback","release-review")
ROLES={"engine-wheel","addon-wheel","engine-build","host-build","scope-plan",
       "dependency-plan","dependency-inventory","dependency-closure","dependency-lock",
       "wheelhouse-sbom","runtime-sbom"}|{"gate-"+g for g in GATES}
HOST_ROLES={"stock":"host-stock-wheel","guard":"host-guard-wheel","lds-fp16":"host-lds-fp16-wheel"}
OPENSSL="/usr/bin/openssl"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value,str) and SHA256.fullmatch(value) is not None


def read_regular(path,limit):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        info=os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size<=limit,"invalid control file")
        data=stream.read(limit+1)
    require(len(data)<=limit,"control file exceeds bound")
    return data


def openssl(*args):
    return subprocess.run([OPENSSL,*map(str,args)],check=True,capture_output=True,
                          env={"PATH":"/usr/bin:/bin","LC_ALL":"C","OPENSSL_CONF":os.devnull},
                          timeout=30).stdout


def signed_manifest(manifest,manifest_sha,public_key,key_sha,signature):
    require(valid_sha(manifest_sha) and valid_sha(key_sha),"independent manifest and key digests required")
    raw=read_regular(manifest,MAX_CONTROL)
    key=read_regular(public_key,16384)
    sig=read_regular(signature,64)
    require(hashlib.sha256(raw).hexdigest()==manifest_sha and
            hashlib.sha256(key).hexdigest()==key_sha and len(sig)==64,
            "signed control identity mismatch")
    # Verify the exact bytes parsed below, not a mutable original pathname.
    with tempfile.TemporaryDirectory(prefix="alu-signature-") as tmp:
        m,k,s=(Path(tmp)/n for n in ("manifest.json","public.pem","signature"))
        m.write_bytes(raw)
        k.write_bytes(key)
        s.write_bytes(sig)
        der=openssl("pkey","-pubin","-in",k,"-outform","DER")
        # RFC 8410 Ed25519 SubjectPublicKeyInfo: fixed prefix + 32-byte key.
        require(len(der)==44 and der.startswith(bytes.fromhex("302a300506032b6570032100")),
                "expected pinned Ed25519 public key")
        openssl("pkeyutl","-verify","-pubin","-inkey",k,"-rawin","-in",m,"-sigfile",s)
    return json.loads(raw,object_pairs_hook=unique_object,parse_float=finite_float,
                      parse_constant=reject_constant)


def validate_manifest(value):
    require(isinstance(value,dict) and set(value)=={
        "schema","purpose","source_commit","source_tree","host_commit",
        "engine_version","addon_version","scope","gates","files"}
        and type(value["schema"]) is int and value["schema"]==1
        and value["purpose"]=="candidate-evidence-review"
        and all(isinstance(value[k],str) and OID.fullmatch(value[k])
                for k in ("source_commit","source_tree"))
        and value["host_commit"]==HOST_COMMIT,"invalid candidate manifest")
    for key,old in (("engine_version","0.13.3"),("addon_version","0.9.16")):
        require(isinstance(value[key],str) and str(Version(value[key]))==value[key]
                and Version(value[key])>Version(old),"historical or invalid candidate version")
    scope=value["scope"]
    require(isinstance(scope,dict) and set(scope)=={"gpu_arch","dtype","experimental_pcie",
            "host_variants","matrix_sha256"} and scope["gpu_arch"]=="gfx1030"
            and scope["dtype"]=="float16" and scope["experimental_pcie"] is False
            and valid_sha(scope["matrix_sha256"]) and isinstance(scope["host_variants"],list)
            and bool(scope["host_variants"]) and all(x in HOST_ROLES for x in scope["host_variants"])
            and scope["host_variants"]==sorted(set(scope["host_variants"]))
            and "stock" in scope["host_variants"],"unreviewed candidate scope")
    require(isinstance(value["gates"],dict) and set(value["gates"])==set(GATES)
            and all(v=="reviewed-pass" for v in value["gates"].values()),
            "mandatory gate review incomplete")
    files=value["files"]
    roles=ROLES|{HOST_ROLES[v] for v in scope["host_variants"]}
    require(isinstance(files,dict) and set(files)==roles,"candidate file roles incomplete or unexpected")
    paths=set()
    for role,row in files.items():
        require(isinstance(row,dict) and set(row)=={"path","size","sha256"}
                and isinstance(row["path"],str) and
                all(PART.fullmatch(p) and p not in (".","..") for p in row["path"].split("/"))
                and row["path"] not in paths and type(row["size"]) is int
                and 0<row["size"]<=MAX_FILE and valid_sha(row["sha256"]),
                "invalid candidate file identity")
        require((role.endswith("-wheel") and row["path"].endswith(".whl")) or
                (not role.endswith("-wheel") and not row["path"].endswith(".whl")),
                "candidate file role/type mismatch")
        paths.add(row["path"])
    require(files["scope-plan"]["sha256"]==scope["matrix_sha256"],"scope matrix identity mismatch")
    wheel_hashes=[r["sha256"] for role,r in files.items() if role.endswith("-wheel")]
    require(len(wheel_hashes)==len(set(wheel_hashes)),"candidate wheel identity reused")
    return value


def verify_bundle(bundle,manifest):
    root=Path(bundle).resolve(strict=True)
    require(root.is_dir(),"candidate bundle must be a directory")
    actual=set()
    for path in root.rglob("*"):
        require(not path.is_symlink() and path.resolve()==path,"redirected candidate path")
        if not path.is_dir():
            require(path.is_file(),"nonregular candidate file")
            actual.add(path.relative_to(root).as_posix())
    require(actual=={r["path"] for r in manifest["files"].values()},
            "candidate bundle inventory mismatch")
    result={}
    for role,row in manifest["files"].items():
        path=root/row["path"]
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as stream:
            info=os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size==row["size"] and
                    hashlib.file_digest(stream,"sha256").hexdigest()==row["sha256"],
                    "candidate file digest mismatch: "+role)
        result[role]=path
    return result


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),"-c","core.hooksPath=/dev/null",*args],
                                   env=ENV,stderr=subprocess.DEVNULL,timeout=120)


def verify_source_checkout(root,commit,tree):
    root=Path(root).resolve(strict=True)
    require(Path(os.fsdecode(git(root,"rev-parse","--show-toplevel").rstrip(b"\n"))).resolve()==root,
            "candidate source root mismatch")
    require(git(root,"rev-parse","HEAD").strip().decode()==commit and
            git(root,"rev-parse","HEAD^{tree}").strip().decode()==tree,
            "candidate source commit/tree mismatch")
    require(not git(root,"status","--porcelain","--untracked-files=all"),
            "candidate source checkout not clean")
    tracked=set()
    for entry in git(root,"ls-tree","-r","-z","--full-tree","HEAD").split(b"\0"):
        if not entry:
            continue
        metadata,rawname=entry.split(b"\t",1)
        mode,kind,blob=metadata.split(b" ")
        name=os.fsdecode(rawname)
        path=root/name
        require(mode in (b"100644",b"100755") and kind==b"blob"
                and path.is_file() and not path.is_symlink() and path.resolve()==path,
                "nonregular or redirected tracked candidate source")
        # Git status can be fooled by assume-unchanged/skip-worktree flags.
        # Independently compare the actual bytes of every tracked source file.
        with path.open("rb") as stream:
            size=os.fstat(stream.fileno()).st_size
            hashed=hashlib.sha1(b"blob "+str(size).encode()+b"\0")
            for block in iter(lambda:stream.read(1024*1024),b""):
                hashed.update(block)
        require(hashed.hexdigest().encode()==blob,"tracked candidate source bytes differ")
        tracked.add(name)
    require(bool(tracked),"empty candidate tree")
    return tracked


def check_artifacts(source,manifest,paths,upstream,wheelhouse,bundle):
    files=manifest["files"]
    tracked=verify_source_checkout(source,manifest["source_commit"],manifest["source_tree"])
    require(set(stage_inputs(source))<=tracked,"untracked source staging input")
    addon=source/"addons/alu_qwen3827"
    addon_inputs={p.relative_to(source).as_posix() for p in addon.glob("*.py")}
    addon_inputs|={"addons/alu_qwen3827/"+n for n in ("pyproject.toml","LICENSE","README.md")}
    require(addon_inputs<=tracked,"untracked add-on staging input")
    require(version_at(source/"wheel/alu_attn")==manifest["engine_version"] and
            version_at(addon)==manifest["addon_version"],"candidate source versions differ")
    verify_wheel(paths["engine-wheel"],source,"engine")
    verify_wheel(paths["addon-wheel"],source,"addon")
    native=verify_native_archive(paths["engine-wheel"])
    engine=read_evidence_json(paths["engine-build"],MAX_CONTROL,sha256=files["engine-build"]["sha256"])
    require(isinstance(engine,dict) and engine.get("schema")==1
            and engine.get("wheel")==paths["engine-wheel"].name
            and engine.get("wheel_sha256")==files["engine-wheel"]["sha256"]
            and engine.get("native_source_identity")==native_identity(source)
            and engine.get("source_sha256")==input_digests(source)
            and engine.get("native_members")==native,"engine build receipt differs")
    # Recheck actual dependency bytes and regenerate the exact closure/SBOM
    # and lock instead of trusting a report's status string.
    closure=wheelhouse_report(paths["dependency-plan"],files["dependency-plan"]["sha256"],
                              paths["dependency-inventory"],files["dependency-inventory"]["sha256"],
                              upstream,wheelhouse)
    approved_closure=read_evidence_json(paths["dependency-closure"],MAX_CONTROL,
                                        sha256=files["dependency-closure"]["sha256"])
    approved_sbom=read_evidence_json(paths["wheelhouse-sbom"],MAX_CONTROL,
                                     sha256=files["wheelhouse-sbom"]["sha256"])
    lock="".join(f'{r["name"]}=={r["version"]} --hash=sha256:{r["sha256"]}\n' for r in closure["wheels"])
    require(closure==approved_closure and sbom(closure)==approved_sbom
            and read_regular(paths["dependency-lock"],MAX_CONTROL)==lock.encode(),
            "dependency closure, lock or wheelhouse SBOM differs")
    plan=read_evidence_json(paths["dependency-plan"],MAX_CONTROL,
                            sha256=files["dependency-plan"]["sha256"])
    roots,env,tags=reviewed_roots(plan,source_inputs(upstream))
    for variant in manifest["scope"]["host_variants"]:
        role=HOST_ROLES[variant]
        path=paths[role]
        identity=verify_stock_preimages(path) if variant=="stock" else verify_variant(path,variant=="lds-fp16")
        require(identity["host_commit"]==HOST_COMMIT,"host source identity mismatch")
        if variant!="stock":
            require(identity["host_version"]=="0.34.0+g62d4bc3c7.rocm100",
                    "host variant version differs from reviewed build policy")
        # Full wheel RECORD and metadata check in addition to source preimages.
        row=inspect_wheel(path,{**files[role],"publisher_evidence_sha256":files["host-build"]["sha256"]},
                          env,tags,host=True)
        require(row["version"]==identity["host_version"],"host wheel identity differs")
        verify_closure(closure["wheels"],roots+[requirement(r) for r in row["requirements"]],env)
    # Recheck file hashes after reading the artifacts. The operator must keep
    # the bundle and dependency directory immutable throughout review.
    require(verify_bundle(bundle,manifest)==paths,"candidate bundle changed")


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","public-key","signature","bundle","source","upstream-source","wheelhouse"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--public-key-sha256",required=True)
    a=parser.parse_args()
    try:
        manifest=validate_manifest(signed_manifest(a.manifest,a.manifest_sha256,
                                                  a.public_key,a.public_key_sha256,a.signature))
        paths=verify_bundle(a.bundle,manifest)
        check_artifacts(a.source.resolve(strict=True),manifest,paths,a.upstream_source,a.wheelhouse,a.bundle)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("Candidate verification refused: "+type(exc).__name__,file=sys.stderr)
        return 1
    print(json.dumps({"status":"signed-candidate-integrity-verified",
                      "commit":manifest["source_commit"],"tree":manifest["source_tree"],
                      "manifest_sha256":a.manifest_sha256,
                      "scope":"integrity and consistency only; independent gate review and explicit publication decision remain external"},
                     sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
