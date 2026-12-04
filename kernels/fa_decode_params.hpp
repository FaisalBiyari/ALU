// SPDX-License-Identifier: GPL-3.0-or-later
// Shared host/device decode ABI. Keep a single definition to prevent layout drift.
//
// 0.7.x note: `int* ns_row` was added in 0.7.0 (decode split schedule) immediately after
// `window`, shifting every later field +8 bytes (DecParams 280 -> 288 bytes). The layout
// below is the authoritative 0.7.x ABI.
#pragma once

struct DecParams {
    const void* q;
    const void* Kc; const void* Vc;
    const int* block_table;
    void* o;
    float* scratch;              // [total_q*NH*nsplit*(HD+2)]; null for nsplit=1
    const int* ctx_len;
    const float* cos; const float* sin;
    int batch, NH, gqa, HD, page, max_blocks, nsplit, window;
    // --- ALU_DEC_NSPLIT_SCHED (0.7.0): context-aware per-row decode split schedule ---
    // When the env gate is ON, the host allocates ns_row[total_q] (int32) and a device
    // pre-kernel fd_ns_resolve fills it from ctx_len before fd_partial. fd_partial splits
    // each row's context into ns_row[row] slices (<= nsplit, the grid's max) and early-exits
    // for sp >= ns_row[row] without touching scratch; fd_combine merges only the first
    // ns_row[row] partials. Schedule (validated W1 sweep): <=1024->4, <=8192->16,
    // <=32768->32, else->nsplit (auto_max). Default (env unset): ns_row==nullptr and every
    // code path below is inert and byte-identical to the legacy fixed-nsplit decode.
    int* ns_row;
    int page_shift, page_mask;   // set by the launcher
    int rotary;                  // 0 none, 1 NeoX, 2 interleaved
    float scale;
    float sc_q, sc_k, sc_v;
    const int* leftpad;          // cache_leftpad[batch]; nullptr => 0
    float* lse_out;              // return_softmax_lse: [batch*nq, NH]; nullptr means do not write
    float softcap;               // <=0 disables it
    const float* alibi;          // [NH] or nullptr
    int nq;                      // rectangular query count per request; ignored when cu_q is set
    int append;                  // set by the launcher based on new_k
    int rotary_dim;              // 0 means the full head_dim
    const int* rotary_pos;       // rotary_seqlens; nullptr means derive position from ctx_len
    int kv_row, v_off;            // row stride and V offset in elements; defaults are HD and 0
    // Packed continuous-batch ABI. Metadata stays on the device during graph replay.
    const int* cu_q;             // [batch+1] query offsets; null means rectangular [B,nq,H,D]
    int total_q;                // allocated query rows, including graph padding
    int causal;                 // bottom-right causal mask when nonzero
    int window_right;           // right window radius; -1 is unbounded
    int attention_chunk;        // 0 disables chunk masking
    long long k_block_stride, k_token_stride, k_head_stride;
    long long v_block_stride, v_token_stride, v_head_stride;
    int block_table_stride;     // row stride in int32 elements (may exceed max_blocks)
};
