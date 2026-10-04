#include "../package/csrc/alu_compiler_policy.h" // ALU_COMPILER_HARDENING_POLICY
// SPDX-License-Identifier: Apache-2.0
// CPU harness for the SAME mapping/mask/split helpers included by the HIP kernel.
#include "fa_decode_index.hpp"
#include "fa_decode_schedule.hpp"
extern "C" void alu_probe(const int* offsets, const int* lengths, const int* leftpad,
                          int batch, int rows, int nq, int append, int causal,
                          int left_count, int right, int chunk, int* results) {
    DecParams p{};
    p.cu_q=offsets; p.ctx_len=lengths; p.leftpad=leftpad; p.batch=batch;
    p.total_q=rows; p.nq=nq; p.append=append; p.causal=causal;
    p.window=left_count; p.window_right=right; p.attention_chunk=chunk;
    for(int i=0;i<rows;i++) {
        auto q=alu_query_index(p,i); auto b=alu_query_bounds(p,q);
        int* o=results+7*i;
        o[0]=q.batch; o[1]=q.token; o[2]=q.length; o[3]=q.active;
        o[4]=b.position; o[5]=b.begin; o[6]=b.end;
    }
}
extern "C" int alu_splits(long long rows,int kv,long long ctx,int cu,int requested) {
    return alu_decode_splits(rows,kv,ctx,cu,requested);
}
extern "C" long long alu_scratch(long long rows,int heads,int dim,int splits) {
    return alu_decode_scratch_elements(rows,heads,dim,splits);
}
