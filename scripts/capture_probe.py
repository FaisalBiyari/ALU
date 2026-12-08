# SPDX-License-Identifier: GPL-3.0-only
"""Private eager diagnostic extension for the pinned vLLM GPU model runner.

No installed-file or class-level changes. Attach only after engine warmup,
to this worker's prepare_inputs method and explicitly selected GDN modules.
A missing hook, altered scheduling, or ambiguous physical state slot fails.
CPU copies synchronize diagnostic reads; do not use this for speed or graphs.
"""
import hashlib
import math
import os
from pathlib import Path
import re

from logit_memory import fingerprint
from model_numerics import require
from compare_model_state import MAX_RECORD_BYTES, MAX_TOTAL_BYTES
from qualification_runtime import save_json

MAX_BATCH_TOKENS = 2048
MAX_STATE_FILES_PER_RANK = 512
MAX_RUNS = 6
DECODE_STEPS = 2


def schedule_rows(batch, expected, histories):
    """Resolve logical names from actual token history, not physical ordering."""
    reqs, counts, starts, flags, tokens, positions = (
        batch[k] for k in ("req_ids","counts","starts","prefilling","tokens","positions"))
    n=len(reqs)
    require(1 <= n <= 3 and len(set(reqs))==n and len(counts)==len(starts)==len(flags)==n
            and all(type(x) is int and x>0 for x in counts)
            and sum(counts)==len(tokens)==len(positions)<=MAX_BATCH_TOKENS,
            "invalid or padded diagnostic schedule")
    # A comparison of batched requests needs actual co-scheduling. Do not
    # silently accept chunked or independently scheduled singleton requests.
    require(n==len(expected),"diagnostic requests were not co-scheduled")
    cursor=0
    rows=[]
    for req,count,start,prefill in zip(reqs,counts,starts,flags,strict=True):
        piece=tokens[cursor:cursor+count]
        require(positions[cursor:cursor+count]==list(range(start,start+count)),
                "actual scheduled positions are not contiguous")
        require(all(type(t) is int and t>=0 for t in piece),"invalid scheduled tokens")
        cursor+=count
        if req not in histories:
            matches=[name for name,ids in expected.items() if ids==piece]
            require(prefill and start==0 and len(matches)==1,
                    "missing complete initial diagnostic prefill")
            name=matches[0]
            require(name not in {r["name"] for r in histories.values()},
                    "duplicate diagnostic logical request")
            hist={"name":name,"tokens":list(piece),"phase":"prefill"}
            histories[req]=hist
        else:
            hist=histories[req]
            require(hist["phase"]=="prefill" and not prefill and count==1
                    and start==len(hist["tokens"]),
                    "expected one non-speculative decode after prefill")
            hist["tokens"].extend(piece)
            hist["phase"]="decode"
        rows.append({"name":hist["name"],"phase":hist["phase"],"start":start,
                     "count":count,"prefix_ids":list(hist["tokens"]),
                     "prefix_sha256":fingerprint(hist["tokens"])})
    require({r["name"] for r in rows}==set(expected)
            and len({r["phase"] for r in rows})==1,"mixed or incomplete diagnostic phase")
    return rows


def validate_schedule(evidence, label, prompts, outputs, tp):
    require(isinstance(evidence,list) and len(evidence)==tp
            and {row["rank"] for row in evidence}==set(range(tp)),
            "missing scheduler evidence on a TP rank")
    canonical=None
    for row in evidence:
        require(row["label"]==label and len(row["batches"])==DECODE_STEPS,
                "incomplete actual diagnostic schedule")
        for index,batch in enumerate(row["batches"]):
            phase="prefill" if index==0 else "decode"
            require(len(batch)==len(prompts) and {r["name"] for r in batch}==set(prompts),
                    "diagnostic batch not fully co-scheduled")
            for r in batch:
                name=r["name"]
                prefix=prompts[name]+outputs[name]["token_ids"][:index]
                require(r["phase"]==phase and r["prefix_ids"]==prefix
                        and r["prefix_sha256"]==fingerprint(prefix)
                        and r["start"]==(0 if index==0 else len(prompts[name]))
                        and r["count"]==(len(prompts[name]) if index==0 else 1),
                        "actual scheduled input/history differs from returned generation")
        if canonical is None:
            canonical=row["batches"]
        else:
            require(row["batches"]==canonical,"TP ranks disagree on actual schedule")
    return evidence


class CaptureProbe:
    def __init__(self, runner, rank, tp, directory, layers):
        self.runner=runner
        self.rank=rank
        self.tp=tp
        self.directory=Path(directory)
        self.layers=layers
        self.original=runner.prepare_inputs
        self.handles=[]
        self.active=False
        self.runs=0
        self.records=[]
        self.untouched=[]
        self.owners={layer:{} for layer in layers}
        self.bytes=0
        self.pending={}
        self.completed=set()
        self.batches=[]
        self.current=[]
        runner.prepare_inputs=self.prepare
        for index,layer in layers.items():
            self.handles.append(layer.register_forward_pre_hook(self.before_layer))
            self.handles.append(layer.register_forward_hook(self.after_layer))

    def begin(self,label,prompts):
        require(not self.active and self.runs<MAX_RUNS
                and re.fullmatch(r"(singleton|batch|reverse|repeat)(/[a-zA-Z0-9_-]+)?",label)
                and isinstance(prompts,dict) and 1<=len(prompts)<=3
                and all(isinstance(k,str) and re.fullmatch(r"[a-zA-Z0-9_-]+",k)
                        and isinstance(v,list) and v for k,v in prompts.items()),
                "invalid diagnostic probe run")
        self.label=label
        self.expected=prompts
        self.histories={}
        self.batches=[]
        self.current=[]
        self.pending={}
        self.completed=set()
        self.active=True
        self.runs+=1

    def check_previous(self):
        if self.current:
            require(self.completed==set(self.layers) and not self.pending,
                    "a selected GDN layer did not execute exactly once")

    def prepare(self,*args,**kwargs):
        batch=self.original(*args,**kwargs)
        if not self.active:
            return batch
        self.check_previous()
        require(len(self.batches)<DECODE_STEPS and batch.num_draft_tokens==0
                and batch.num_reqs==batch.num_reqs_after_padding
                and batch.num_tokens==batch.num_tokens_after_padding
                and batch.num_tokens<=MAX_BATCH_TOKENS,
                "unsupported speculative, padded or extra diagnostic step")
        n=batch.num_reqs
        data={"req_ids":list(batch.req_ids),
              "counts":[int(x) for x in batch.num_scheduled_tokens[:n]],
              "starts":[int(x) for x in batch.num_computed_tokens_np[:n]],
              "prefilling":[bool(x) for x in batch.is_prefilling_np[:n]],
              "tokens":batch.input_ids[:batch.num_tokens].detach().cpu().tolist(),
              "positions":batch.positions[:batch.num_tokens].detach().cpu().tolist()}
        self.current=schedule_rows(data,self.expected,self.histories)
        self.batches.append(self.current)
        self.completed=set()
        return batch

    def state_slots(self,layer):
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
        import torch
        require(not torch.cuda.is_current_stream_capturing(),"state capture during graph capture")
        ctx=get_forward_context()
        require(ctx.cudagraph_runtime_mode.name=="NONE" and isinstance(ctx.attn_metadata,dict),
                "state capture requires eager forward context")
        meta=ctx.attn_metadata.get(layer.prefix)
        require(isinstance(meta,GDNAttentionMetadata) and meta.num_spec_decodes==0
                and meta.spec_sequence_masks is None and meta.spec_state_indices_tensor is None
                and meta.checkpoint is None and meta.flashinfer_checkpoint_plan is None
                and meta.num_actual_tokens==sum(r["count"] for r in self.current)
                and meta.num_decodes+meta.num_prefills==len(self.current),
                "unsupported or ambiguous GDN metadata")
        indices=meta.non_spec_state_indices_tensor
        starts=meta.non_spec_query_start_loc
        require(indices is not None and indices.ndim==1 and len(indices)==len(self.current)
                and starts is not None and starts.ndim==1 and len(starts)==len(self.current)+1,
                "GDN cache slot inventory differs from actual batch")
        slots=indices.detach().cpu().tolist()
        offsets=starts.detach().cpu().tolist()
        expected=[0]
        for row in self.current:
            expected.append(expected[-1]+row["count"])
        require(offsets==expected and all(type(s) is int and s>0 for s in slots)
                and len(set(slots))==len(slots),"ambiguous, null or aliased GDN slots")
        cache=layer.kv_cache
        require(isinstance(cache,(tuple,list)) and len(cache)==2
                and all(t.ndim>=2 and max(slots)<t.shape[0] for t in cache)
                and cache[0].device==cache[1].device,"GDN cache layout mismatch")
        return slots,cache

    def write_state(self,tensor,*,layer,kind,identity,slot,role,reused=False):
        import torch
        import numpy as np
        dtype=str(tensor.dtype).removeprefix("torch.")
        shape=list(tensor.shape)
        size=4*math.prod(shape)
        require(dtype in ("float16","float32","bfloat16") and bool(shape)
                and 0<size<=MAX_RECORD_BYTES and self.bytes+size<=MAX_TOTAL_BYTES//self.tp
                and len(self.records)<MAX_STATE_FILES_PER_RANK,
                "GDN capture exceeds dtype/shape/byte budget")
        raw=tensor.detach().to(device="cpu",dtype=torch.float32).contiguous().numpy()
        require(bool(np.isfinite(raw).all()),"nonfinite GDN state")
        raw=raw.astype("<f4",copy=False).tobytes(order="C")
        require(len(raw)==size,"GDN state serialization differs from shape")
        name=f"state-{len(self.records):04d}"
        path=self.directory/(name+".f32le")
        with path.open("xb") as stream:
            stream.write(raw)
        row={"name":name,"layer":layer,"kind":kind,"identity":identity,"physical_slot":slot,
             "role":role,"reused":reused,"shape":shape,"dtype":dtype,
             "sha256":hashlib.sha256(raw).hexdigest(),"bytes":size}
        self.records.append(row)
        self.bytes+=size
        return row

    def before_layer(self,layer,args):
        if not self.active:
            return
        index=layer.layer_idx
        require(index in self.layers and self.current and index not in self.pending
                and index not in self.completed,"unexpected GDN forward invocation")
        slots,cache=self.state_slots(layer)
        owners=self.owners[index]
        # Only compare previously observed, initialized, currently unselected
        # slots. Never seed or mutate a cache just to manufacture evidence.
        candidates=sorted(set(owners)-set(slots))
        untouched=candidates[0] if candidates else None
        before=[]
        if untouched is not None:
            for kind,tensor in zip(("convolution","recurrent"),cache,strict=True):
                before.append(self.write_state(tensor[untouched],layer=index,kind=kind,
                    identity=owners[untouched],slot=untouched,role="untouched-before"))
        self.pending[index]=(slots,untouched,before)

    def after_layer(self,layer,args,output):
        if not self.active:
            return
        index=layer.layer_idx
        require(index in self.pending,"GDN post-hook without matching pre-hook")
        slots,untouched,before=self.pending.pop(index)
        observed,cache=self.state_slots(layer)
        require(observed==slots,"GDN slot mapping changed during forward")
        owners=self.owners[index]
        for slot,row in zip(slots,self.current,strict=True):
            identity={"run":self.label,"sequence":row["name"],"phase":row["phase"],
                      "prefix_sha256":row["prefix_sha256"]}
            prior=owners.get(slot)
            reused=prior is not None and (prior["run"],prior["sequence"])!=(identity["run"],identity["sequence"])
            for kind,tensor in zip(("convolution","recurrent"),cache,strict=True):
                self.write_state(tensor[slot],layer=index,kind=kind,identity=identity,
                                 slot=slot,role="after",reused=reused)
            owners[slot]=identity
        if untouched is not None:
            for previous,(kind,tensor) in zip(before,zip(("convolution","recurrent"),cache,strict=True),strict=True):
                after=self.write_state(tensor[untouched],layer=index,kind=kind,
                    identity=previous["identity"],slot=untouched,role="untouched-after")
                self.untouched.append({"before":previous["name"],"after":after["name"],
                                       "during":{"run":self.label,"phase":self.current[0]["phase"]},
                                       "selected_slots":list(slots),
                                       "same_bytes":previous["sha256"]==after["sha256"]})
        self.completed.add(index)

    def finish(self):
        require(self.active and len(self.batches)==DECODE_STEPS,"incomplete diagnostic probe")
        self.check_previous()
        self.active=False
        return {"rank":self.rank,"label":self.label,"batches":self.batches}

    def close(self):
        require(not self.active and self.runs==MAX_RUNS,"incomplete diagnostic run inventory")
        self.runner.prepare_inputs=self.original
        for handle in self.handles:
            handle.remove()
        report={"schema":1,"rank":self.rank,"tp":self.tp,"layers":sorted(self.layers),
                "records":self.records,"untouched":self.untouched,"bytes":self.bytes}
        save_json(self.directory/"manifest.json",report)
        return {"rank":self.rank,"manifest_sha256":hashlib.sha256(
            (self.directory/"manifest.json").read_bytes()).hexdigest()}


class QualificationCaptureExtension:
    """Named control RPCs only, resolved from the reviewed diagnostic checkout."""
    def alu_capture_install(self,root,source_sha,tp,layers):
        require(os.getenv("ALU_C16_LOGITS_WORKER")=="1"
                and os.getenv("ALU_CI_ISOLATED_RUNNER")=="1"
                and hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==source_sha,
                "capture extension requires reviewed isolated diagnostic source")
        from vllm.distributed import get_tensor_model_parallel_rank,get_tensor_model_parallel_world_size
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        rank=get_tensor_model_parallel_rank()
        require(get_tensor_model_parallel_world_size()==tp
                and self.vllm_config.model_config.enforce_eager
                and not self.vllm_config.cache_config.enable_prefix_caching
                and self.vllm_config.speculative_config is None
                and isinstance(self.model_runner,GPUModelRunner)
                and self.model_runner.prepare_inputs.__func__ is GPUModelRunner.prepare_inputs
                and not hasattr(self,"_alu_capture_probe"),"unsupported capture worker configuration")
        root=Path(root)
        require(root.is_dir() and root.resolve()==root and root.stat().st_uid==os.geteuid()
                and root.stat().st_mode&0o777==0o700,"capture directory must be private")
        selected={}
        require(isinstance(layers,list) and len(layers)<=2 and len(set(layers))==len(layers)
                and all(type(x) is int and x>=0 for x in layers),"invalid GDN layer selection")
        if layers:
            from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
            for _,module in self.get_model().named_modules():
                if isinstance(module,QwenGatedDeltaNetAttention) and module.layer_idx in layers:
                    require(module.layer_idx not in selected,"duplicate GDN layer identity")
                    selected[module.layer_idx]=module
        require(set(selected)==set(layers),"requested GDN layers not found")
        directory=root/f"rank-{rank}"
        directory.mkdir(mode=0o700)
        self._alu_capture_probe=CaptureProbe(self.model_runner,rank,tp,directory,selected)
        return {"rank":rank,"source_sha256":source_sha,"layers":sorted(selected)}

    def alu_capture_begin(self,label,prompts):
        self._alu_capture_probe.begin(label,prompts)
        return self._alu_capture_probe.rank

    def alu_capture_finish(self):
        return self._alu_capture_probe.finish()

    def alu_capture_close(self):
        result=self._alu_capture_probe.close()
        del self._alu_capture_probe
        return result
