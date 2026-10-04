#!/usr/bin/env python3
"""GPU qualification for ALU packed decode and linear speculative verification.

This is an attention-kernel canary, NOT an end-to-end vLLM or RCCL benchmark.
Run separately on each GPU, or with torchrun (LOCAL_RANK selects its GPU). The
TP sweep tests rank-local head geometry; it does not execute TP collectives.
The CPU oracle deliberately uses request loops and host copies outside timing.
"""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import torch


def tensor(values, device):
    return torch.tensor(values, dtype=torch.int32, device=device)


def reference(q, kc, vc, bt, lengths, offsets, *, v_off=0, causal=True,
              window=(-1,-1), leftpad=None, chunk=0, softcap=0.0):
    """Independent float64 reference; no use of the kernel's mapping/bounds helpers."""
    q,kc,vc=q.detach().cpu().double(),kc.detach().cpu().double(),vc.detach().cpu().double()
    bt,lengths,offsets=bt.cpu().long(),lengths.cpu().long(),offsets.cpu().long()
    dim=q.shape[-1]; page=kc.shape[1]; hk=kc.shape[2]; hq=q.shape[1]
    output=torch.zeros_like(q)
    lse=torch.full(q.shape[:-1],-float('inf'),dtype=torch.float64)
    for b in range(len(lengths)):
        start,end=int(offsets[b]),int(offsets[b+1]); n=int(lengths[b]); qn=end-start
        if not qn or not n:
            continue
        ix=torch.arange(n); blocks=bt[b,ix//page]; slots=ix%page
        keys=kc[blocks,slots,:,:dim].repeat_interleave(hq//hk,dim=1)
        vals=vc[blocks,slots,:,v_off:v_off+dim].repeat_interleave(hq//hk,dim=1)
        pos=torch.arange(qn)+n-qn
        scores=torch.einsum('qhd,khd->qhk',q[start:end],keys)/math.sqrt(dim)
        if softcap:
            scores=softcap*torch.tanh(scores/softcap)
        valid=torch.ones(qn,n,dtype=torch.bool)
        if causal:
            valid &= ix[None,:] <= pos[:,None]
        if window[0]>=0:
            valid &= ix[None,:] >= pos[:,None]-window[0]
        if window[1]>=0:
            valid &= ix[None,:] <= pos[:,None]+window[1]
        if leftpad is not None:
            valid &= ix[None,:]>=int(leftpad[b])
        if chunk:
            # Negative query positions have no chunk restriction; the causal mask
            # still makes their rows empty when the cache is shorter than queries.
            restricted=pos>=0
            valid &= (~restricted[:,None]) | ((ix[None,:]//chunk)==(pos[:,None]//chunk))
        scores=scores.masked_fill(~valid[:,None,:],-float('inf'))
        logs=torch.logsumexp(scores,dim=-1)
        probs=torch.softmax(scores,dim=-1).nan_to_num(0.0)
        output[start:end]=torch.einsum('qhk,khd->qhd',probs,vals)
        lse[start:end]=logs
    return output,lse


def assert_result(out,lse,ref,logs,dtype):
    out,lse=out.detach().cpu().double(),lse.detach().cpu().double()
    if not torch.isfinite(out).all() or torch.isnan(lse).any():
        raise AssertionError('nonfinite output or NaN LSE')
    tol={torch.float16:0.008,torch.bfloat16:0.035,torch.float32:0.0005}[dtype]
    torch.testing.assert_close(out,ref,atol=tol,rtol=tol)
    torch.testing.assert_close(lse,logs,atol=tol*2,rtol=tol*2)
    return float((out-ref).abs().max()) if out.numel() else 0.0


def case_data(batch,hq,hk,dim,dtype,device,nq,layout,append):
    page=1024; width=2
    qlens=[(0 if b%7==6 else max(1,nq-(b%max(1,nq)))) for b in range(batch)]
    offsets=[0]
    for x in qlens:
        offsets.append(offsets[-1]+x)
    rows=offsets[-1]+3  # Graph padding must be zeroed, not mapped to request zero.
    contexts=[(0,1,31,1023,1024,1025)[(b+2)%6] for b in range(batch)]
    contexts=[min(c,page*width-qlens[b]) if append else c for b,c in enumerate(contexts)]
    bt=torch.randperm(batch*width,device=device,dtype=torch.int64).int().view(batch,width)
    if layout=='separate':
        kc=torch.randn(batch*width,page,hk,dim,device=device,dtype=dtype)*0.2
        vc=torch.randn_like(kc)*0.2; v_off=0
    else:
        shape=(batch*width,hk,page,2*dim) if layout=='head-major' else (batch*width,page,hk,2*dim)
        base=torch.randn(shape,device=device,dtype=dtype)*0.2
        kc=base.transpose(1,2) if layout=='head-major' else base
        vc=kc;v_off=dim
    q=torch.randn(rows,hq,dim,device=device,dtype=dtype)*0.2
    nk=torch.randn(rows,hk,dim,device=device,dtype=dtype)*0.2 if append else None
    nv=torch.randn_like(nk) if append else None
    return q,kc,vc,bt,tensor(contexts,device),tensor(offsets,device),nk,nv,v_off,qlens


def run_case(api,batch,tp,dim,dtype,device,nq,layout,append,split,window=(-1,-1),causal=True,chunk=0):
    hq,hk=api['heads'](24,4,tp)
    q,kc,vc,bt,seq,cu,nk,nv,off,qlens=case_data(batch,hq,hk,dim,dtype,device,nq,layout,append)
    leftpad=torch.minimum(seq,torch.ones_like(seq))
    args=dict(v_off=off,new_k=nk,new_v=nv,return_lse=True,num_splits=split,
              causal=causal,window_size=window,attention_chunk=chunk,cache_leftpad=leftpad)
    # Non-default stream tests current-stream launch and cache-append ordering.
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out,lse=api['attention'](q,kc,vc,bt,seq,cu,**args)
    stream.synchronize()
    # Native code never commits lengths. The reference uses post-append lengths.
    effective=seq+tensor(qlens,device) if append else seq
    if append:
        offset_host=cu.cpu().tolist(); before=seq.cpu().tolist(); table=bt.cpu().tolist()
        for b,qn in enumerate(qlens):
            for j in range(qn):
                pos=before[b]+j; block=table[b][pos//kc.shape[1]];slot=pos%kc.shape[1]
                torch.testing.assert_close(kc[block,slot,:,:dim],nk[offset_host[b]+j])
                torch.testing.assert_close(vc[block,slot,:,off:off+dim],nv[offset_host[b]+j])
    ref,logs=reference(q,kc,vc,bt,effective,cu,v_off=off,causal=causal,window=window,
                       leftpad=leftpad.cpu(),chunk=chunk)
    error=assert_result(out,lse,ref,logs,dtype)
    return dict(batch=batch,tp_geometry=tp,head_dim=dim,dtype=str(dtype),query_rows=q.shape[0],
                max_query_len=nq,layout=layout,append=append,requested_splits=split,
                causal=causal,window=list(window),chunk=chunk,max_abs_error=error,status='PASS')


def isolation_and_graph(api,device,dtype,batch=4):
    # All requests have five verification rows and disjoint pages. Context includes all rows.
    b,hq,hk,d=batch,6,1,64
    q,k,v,bt,seq,cu,_,_,off,_=case_data(b,hq,hk,d,dtype,device,5,'head-major',False)
    cu.copy_(tensor(list(range(0,5*b+1,5)),device));seq.fill_(32)
    # case_data has fewer active rows for ragged inputs; provide a fixed larger capacity.
    q=torch.randn(5*b+4,hq,d,device=device,dtype=dtype)*0.2
    ws=api['workspace'](q,k,bt,return_lse=True)
    def execute():
        return api['attention'](q,k,v,bt,seq,cu,v_off=off,workspace=ws,return_lse=True)
    baseline=execute()[0].clone()
    torch.cuda.synchronize()
    # Change request 0's final speculative K/V. Rows 0..3 and other requests must not change.
    block=int(bt[0,0]);k[block,31,:,:d].fill_(5);v[block,31,:,off:off+d].fill_(10)
    altered=execute()[0].clone()
    torch.cuda.synchronize()
    torch.testing.assert_close(altered[:4],baseline[:4],rtol=0,atol=0)
    torch.testing.assert_close(altered[5:5*b],baseline[5:5*b],rtol=0,atol=0)
    if torch.equal(altered[4],baseline[4]):
        raise AssertionError('poison test did not change the permitted last query')
    # A shared prefix page is safe for read-only attention. No append/COW claim is made.
    bt[1].copy_(bt[0])
    expected,logs=reference(q,k,v,bt,seq,cu,v_off=off)
    assert_result(*execute(),expected,logs,dtype)
    # Warm up on a side stream before capture, with caller-owned independent buffers.
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        execute();execute()
    side.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute()
    graph.replay();torch.cuda.synchronize()
    assert_result(ws.output,ws.lse,expected,logs,dtype)
    # Metadata VALUES and page order change while shapes/addresses remain fixed.
    lengths=[(0,2,1,5)[i%4] for i in range(b)]
    offsets=[0]
    for length in lengths:
        offsets.append(offsets[-1]+length)
    cu.copy_(tensor(offsets,device));seq.copy_(tensor([(0,1,19,28)[i%4] for i in range(b)],device))
    bt.copy_(bt.flip(0));q.mul_(0.5)
    expected,logs=reference(q,k,v,bt,seq,cu,v_off=off)
    graph.replay();torch.cuda.synchronize()
    assert_result(ws.output,ws.lse,expected,logs,dtype)
    # Two independent streams and workspaces, with an explicit default-stream dependency.
    work=[api['workspace'](q,k,bt,return_lse=True) for _ in range(2)]
    streams=[torch.cuda.Stream(device=device) for _ in range(2)]
    for s,w in zip(streams,work):
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            api['attention'](q,k,v,bt,seq,cu,v_off=off,workspace=w,return_lse=True)
    for s,w in zip(streams,work):
        s.synchronize();assert_result(w.output,w.lse,expected,logs,dtype)
    return dict(test='request_isolation_future_mask_shared_prefix_graph_replay_two_streams',batch=batch,status='PASS')


def oracle_self_test():
    # Compare the independent oracle against a manually masked SDPA example on CPU.
    torch.manual_seed(23)
    q=torch.randn(5,2,16,dtype=torch.float64)
    k=torch.randn(1,8,1,16,dtype=torch.float64);v=torch.randn_like(k)
    bt=torch.tensor([[0]],dtype=torch.int32);seq=torch.tensor([8],dtype=torch.int32)
    cu=torch.tensor([0,5],dtype=torch.int32)
    out,logs=reference(q,k,v,bt,seq,cu)
    keys=k[0].repeat_interleave(2,dim=1).transpose(0,1)
    vals=v[0].repeat_interleave(2,dim=1).transpose(0,1)
    mask=torch.arange(8)[None,:] <= torch.arange(3,8)[:,None]
    check=torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1),keys,vals,
                                                          attn_mask=mask,is_causal=False)
    torch.testing.assert_close(out,check.transpose(0,1),atol=1e-12,rtol=1e-12)
    assert torch.isfinite(logs).all()
    print('CPU_ORACLE_SELF_TEST_PASS (no HIP execution)')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',type=int,default=int(os.getenv('LOCAL_RANK','0')))
    parser.add_argument('--full',action='store_true',help='expand layouts, precision, query lengths and batch grid')
    parser.add_argument('--oracle-self-test',action='store_true')
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if args.oracle_self_test:
        oracle_self_test();return
    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit('ERROR: ROCm PyTorch with a visible GPU is required; no GPU tests ran')
    torch.cuda.set_device(args.device);device=torch.device('cuda',args.device)
    props=torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(':')[0]!='gfx1030':
        raise SystemExit(f'ERROR: this qualification target is gfx1030, got {props.gcnArchName}')
    from alu_attn import paged_attention,create_decode_workspace,_C
    from alu_attn.concurrency import local_head_geometry
    api=dict(attention=paged_attention,workspace=create_decode_workspace,heads=local_head_geometry)
    if getattr(_C,'DECODE_ABI_VERSION',0)<3:
        raise SystemExit('ERROR: native decode ABI 3 is required')
    torch.manual_seed(917);torch.set_num_threads(2)
    batches=(1,2,4,8,16,32,64) if args.full else (1,4,64)
    dtypes=(torch.float16,torch.bfloat16,torch.float32) if args.full else (torch.float16,)
    dims=(128,256) if args.full else (256,)
    qlens=(1,2,3,5) if args.full else (2,)
    layouts=('separate','token-major','head-major') if args.full else ('head-major',)
    records=[];start=time.time()
    try:
        for batch,tp,dim,dtype,nq,layout,append in itertools.product(
                batches,(1,2,4,8),dims,dtypes,qlens,layouts,(False,True)):
            record=run_case(api,batch,tp,dim,dtype,device,nq,layout,append,0)
            records.append(record);print(json.dumps(record),flush=True)
        for split,causal,window,chunk in ((1,True,(-1,-1),0),(4,True,(31,0),0),
                (1,False,(15,2),0),(4,True,(-1,-1),16)):
            records.append(run_case(api,4,4,128,torch.float16,device,5,'head-major',False,
                                    split,window,causal,chunk))
        for batch in (4,64):
            records.append(isolation_and_graph(api,device,torch.float16,batch))
        status='PASS'
    except Exception as error:
        status='FAIL'
        records.append(dict(status='FAIL',error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        report=dict(status=locals().get('status','FAIL'),device=props.name,arch=props.gcnArchName,
            torch=torch.__version__,hip=torch.version.hip,seconds=time.time()-start,
            scope='rank-local attention only; no serving scheduler or RCCL collective validation',cases=records)
        if args.report:
            path=args.report.with_name(args.report.stem+f'-gpu{args.device}'+args.report.suffix)
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)


if __name__=='__main__':
    main()
