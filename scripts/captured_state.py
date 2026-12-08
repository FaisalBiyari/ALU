# SPDX-License-Identifier: GPL-3.0-only
"""Validate real, bounded per-rank GDN capture manifests and compare logical states.

CaptureProbe records physical slots but comparison keys never assume the same
slot allocation across arms. All files must be present and hash/shape/finite
valid; missing reuse or untouched coverage is not a state pass.
"""
import hashlib
import json
import math
from pathlib import Path
import re

from compare_model_state import MAX_RECORD_BYTES, MAX_TOTAL_BYTES, read_vector, state_metrics
from model_numerics import POLICY, require

HEX=re.compile(r"[0-9a-f]{64}")
NAME=re.compile(r"state-\d{4}")
KINDS=("convolution","recurrent")
MAX_MANIFEST=4*1024**2


def bounded_manifest(path,expected):
    require(isinstance(expected,str) and HEX.fullmatch(expected) and path.is_file()
            and not path.is_symlink(),"missing state manifest")
    with path.open("rb") as stream:
        raw=stream.read(MAX_MANIFEST+1)
    require(len(raw)<=MAX_MANIFEST and hashlib.sha256(raw).hexdigest()==expected,
            "state manifest digest or size differs")
    return json.loads(raw)


def logical_key(rank,row):
    identity=row["identity"]
    return (rank,row["layer"],identity["run"],identity["sequence"],identity["phase"],
            row["kind"],identity["prefix_sha256"])


def load_inventory(root,result,context):
    root=Path(root)
    tp=context["cell"]["tp"]
    layers=context["gdn_layers"]
    manifests=result["probe_manifests"]
    require(root.is_dir() and not root.is_symlink()
            and len(manifests)==tp and {m["rank"] for m in manifests}==set(range(tp))
            and {p.name for p in root.iterdir()}=={f"rank-{rank}" for rank in range(tp)},
            "missing or unexpected state capture rank inventory")
    captures={}
    coverage={}
    total=0
    for entry in manifests:
        rank=entry["rank"]
        folder=root/f"rank-{rank}"
        require(folder.is_dir() and not folder.is_symlink(),"redirected rank evidence")
        manifest=bounded_manifest(folder/"manifest.json",entry["manifest_sha256"])
        require(manifest["schema"]==1 and manifest["rank"]==rank and manifest["tp"]==tp
                and manifest["layers"]==layers and isinstance(manifest["records"],list)
                and len(manifest["records"])<=512,"state manifest scope mismatch")
        by_name={}
        expected=set()
        for label,evidence in result["schedule"].items():
            batch=next(r["batches"] for r in evidence if r["rank"]==rank)
            for step in batch:
                for row in step:
                    for layer in layers:
                        for kind in KINDS:
                            expected.add((rank,layer,label,row["name"],row["phase"],kind,row["prefix_sha256"]))
        rank_bytes=0
        found=set()
        slots_by_event={}
        last_owner={}
        for row in manifest["records"]:
            name=row["name"]
            require(isinstance(name,str) and NAME.fullmatch(name) and name not in by_name
                    and row["layer"] in layers and row["kind"] in KINDS
                    and row["dtype"] in ("float16","float32","bfloat16")
                    and type(row["physical_slot"]) is int and row["physical_slot"]>0
                    and type(row["reused"]) is bool
                    and row["role"] in ("after","untouched-before","untouched-after"),
                    "invalid state record identity")
            require(isinstance(row["shape"],list) and 1<=len(row["shape"])<=8
                    and all(type(n) is int and n>0 for n in row["shape"]),"invalid state shape")
            size=4*math.prod(row["shape"])
            require(size==row["bytes"] and size<=MAX_RECORD_BYTES,"invalid state record byte count")
            rank_bytes+=size
            require(rank_bytes<=MAX_TOTAL_BYTES//tp,"per-rank state byte budget exceeded")
            # Read one record at a time, checking hash, size and finite values.
            read_vector(folder,name,row,row["sha256"])
            by_name[name]=row
            key=logical_key(rank,row)
            require(key in expected,"state record not tied to actual scheduled history")
            if row["role"]=="after":
                require(key not in found,"duplicate scheduled state")
                found.add(key)
                captures[key]=(folder,row)
                event=(row["layer"],row["identity"]["run"],row["identity"]["phase"],row["kind"])
                slots=slots_by_event.setdefault(event,[])
                require(row["physical_slot"] not in slots,"aliased captured state slots")
                slots.append(row["physical_slot"])
                slot_key=(row["layer"],row["kind"],row["physical_slot"])
                prior=last_owner.get(slot_key)
                owner=(row["identity"]["run"],row["identity"]["sequence"])
                require(row["reused"] is (prior is not None and prior!=owner),
                        "incorrect physical slot reuse declaration")
                last_owner[slot_key]=owner
        require(found==expected,"incomplete actual GDN state coverage")
        require(rank_bytes==manifest["bytes"] and
                {p.name for p in folder.iterdir()}=={"manifest.json",*(n+".f32le" for n in by_name)},
                "unexpected state file inventory")
        total+=rank_bytes
        used=set()
        untouched_counts={(layer,kind):0 for layer in layers for kind in KINDS}
        untouched_failures=[]
        for pair in manifest["untouched"]:
            before,after=by_name[pair["before"]],by_name[pair["after"]]
            require(pair["before"] not in used and pair["after"] not in used
                    and before["role"]=="untouched-before" and after["role"]=="untouched-after"
                    and all(before[k]==after[k] for k in ("identity","physical_slot","kind","layer","dtype","shape")),
                    "invalid untouched state pair")
            event=(before["layer"],pair["during"]["run"],pair["during"]["phase"],before["kind"])
            slots=slots_by_event[event]
            require(sorted(slots)==sorted(pair["selected_slots"])
                    and before["physical_slot"] not in slots,"untouched state slot was selected")
            equal=before["sha256"]==after["sha256"]
            require(pair["same_bytes"] is equal,"incorrect untouched state receipt")
            used.update((pair["before"],pair["after"]))
            untouched_counts[(before["layer"],before["kind"])]+=1
            if not equal:
                untouched_failures.append(pair)
        require(used=={n for n,r in by_name.items() if r["role"]!="after"},
                "unpaired untouched state evidence")
        for layer in layers:
            for kind in KINDS:
                reused=sum(r["reused"] and r["identity"]["phase"]=="prefill"
                           for r in by_name.values() if r["role"]=="after"
                           and r["layer"]==layer and r["kind"]==kind)
                coverage[f"{rank}/{layer}/{kind}"]={"reused_prefills":reused,
                    "untouched_pairs":untouched_counts[(layer,kind)],
                    "untouched_failures":sum(by_name[x["before"]]["layer"]==layer
                        and by_name[x["before"]]["kind"]==kind for x in untouched_failures)}
    require(total<=MAX_TOTAL_BYTES,"total state byte budget exceeded")
    return {"captures":captures,"coverage":coverage,"bytes":total,"layers":layers}


def compare_inventories(reference,active,*,strict=False):
    require(reference["layers"]==active["layers"],"state layer scope differs")
    if not reference["layers"]:
        return {"status":"not-requested"}
    def compare_record(key,left,right):
        folder,r=left
        other,a=right
        if r["identity"]["prefix_sha256"]!=a["identity"]["prefix_sha256"]:
            return {"logical":list(key),"status":"not-aligned","reason":"different actual input history"}
        require(r["shape"]==a["shape"] and r["dtype"]==a["dtype"],"state shape or dtype differs")
        av=read_vector(folder,r["name"],r,r["sha256"])
        bv=read_vector(other,a["name"],a,a["sha256"])
        metrics=state_metrics(av,bv,r["kind"],exact=strict)
        if strict:
            metrics["byte_exact"]=r["sha256"]==a["sha256"]
            if not metrics["byte_exact"]:
                metrics["status"]="failed"
        return {"logical":list(key),**metrics}
    def without_prefix(inv):
        return {key[:-1]:row for key,row in inv["captures"].items()}
    ref,act=without_prefix(reference),without_prefix(active)
    require(len(ref)==len(reference["captures"]) and len(act)==len(active["captures"])
            and set(ref)==set(act),"logical GDN request inventory differs")
    def order(key):
        rank,layer,run,sequence,phase,kind=key
        group=run.split("/")[0]
        return (("singleton","batch","reverse","repeat").index(group),run,
                ("prefill","decode").index(phase),layer,rank,sequence,kind)
    rows=[compare_record(key,ref[key],act[key]) for key in sorted(ref,key=order)]
    self_rows={}
    for arm, inv in (("reference",ref),("active",act)):
        comparisons=[]
        for key in sorted(inv,key=order):
            rank,layer,run,sequence,phase,kind=key
            if run.startswith("singleton/"):
                continue
            base=(rank,layer,"singleton/"+sequence,sequence,phase,kind)
            require(base in inv,"missing singleton model-state reference")
            comparisons.append(compare_record(key,inv[base],inv[key]))
        self_rows[arm]=comparisons
    coverage={"reference":reference["coverage"],"active":active["coverage"]}
    complete=all(x["reused_prefills"]>0 and x["untouched_pairs"]>0
                 and x["untouched_failures"]==0 for arm in coverage.values() for x in arm.values())
    failures=[row for row in rows if row["status"]!="passed"]
    self_ok=all(row["status"]=="passed" for group in self_rows.values() for row in group)
    return {"status":"bounded-state-gates-passed" if complete and not failures and self_ok else "failed",
            "policy":POLICY["id"],"layers":reference["layers"],"coverage":coverage,
            "bytes":{"reference":reference["bytes"],"active":active["bytes"]},
            "records":rows,"self_comparisons":self_rows,
            "first_failed_logical_record":failures[0] if failures else None,
            "scope":"selected GDN layers and actual scheduled histories; no full-model or timing equivalence claim"}
