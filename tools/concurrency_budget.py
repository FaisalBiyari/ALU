#!/usr/bin/env python3
"""Estimate rank-local full-attention KV memory; supply the ACTUAL layer count.

Excludes weights, linear-attention/recurrent state, MTP state, prefix caching,
activations, allocator fragmentation, graphs, and collective buffers. This is not
an admission controller and does not promise that a particular batch fits.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('alu_budget_math',ROOT/'package/alu_attn/concurrency.py')
maths=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=maths
spec.loader.exec_module(maths)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attention-layers',type=int,required=True)
    p.add_argument('--query-heads',type=int,default=24)
    p.add_argument('--kv-heads',type=int,default=4)
    p.add_argument('--head-dim',type=int,default=256)
    p.add_argument('--tp',type=int,choices=(1,2,4,8),required=True)
    p.add_argument('--requests',type=int,default=64)
    p.add_argument('--context',type=int,required=True,help='prompt plus generated tokens per request')
    p.add_argument('--lookahead',type=int,default=0)
    p.add_argument('--page-size',type=int,default=1024)
    p.add_argument('--element-bytes',type=int,default=2)
    a=p.parse_args()
    if a.requests<1:
        p.error('--requests must be positive')
    try:
        hq,hk=maths.local_head_geometry(a.query_heads,a.kv_heads,a.tp)
        size=maths.full_attention_kv_bytes([a.context]*a.requests,attention_layers=a.attention_layers,
            local_kv_heads=hk,head_dim=a.head_dim,element_bytes=a.element_bytes,
            page_size=a.page_size,lookahead_tokens=a.lookahead)
    except ValueError as e:
        p.error(str(e))
    print(json.dumps(dict(requests=a.requests,tp=a.tp,local_query_heads=hq,local_kv_heads=hk,
                         kv_bytes_per_rank=size,kv_gib_per_rank=size/(1024**3),
                         scope='full-attention KV only; excludes all other GPU allocations'),indent=2))


if __name__=='__main__':
    main()
