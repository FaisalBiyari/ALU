# SPDX-License-Identifier: Apache-2.0
"""ALU Attention adapter for the vLLM 0.30 Triton backend contract.

The Triton metadata builder and do_kv_cache_update remain inherited. Cache updates
occur outside forward in this contract; NEVER append K/V a second time here.
This adapter is a source candidate: run the target-machine validation matrix.
"""
import os

import torch
from alu_attn import _C
from alu_attn.concurrency import SUPPORTED_GQA, SUPPORTED_HEAD_DIMS
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)


class AluAttentionBackend(TritonAttentionBackend):
    @staticmethod
    def get_name():
        return "ALU"

    @classmethod
    def supports_batch_invariance(cls):
        # Split count can change with batch size; floating-point reductions may differ.
        return False

    @staticmethod
    def get_impl_cls():
        return AluAttentionImpl


class AluAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(_C, "DECODE_ABI_VERSION", 0) < 3:
            raise RuntimeError("ALU Attention ABI 3 is required; rebuild alu_attn")
        if not torch.version.hip:
            raise RuntimeError("this ALU adapter requires ROCm PyTorch")
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        if arch.split(":", 1)[0] != "gfx1030":
            raise RuntimeError(f"this ALU adapter targets gfx1030, got {arch}")
        self._alu_disabled = os.getenv("ALU_DISABLE", "0") == "1"
        self._alu_strict_decode = os.getenv("ALU_STRICT_DECODE", "0") == "1"
        # A conservative dispatch policy, not a kernel limit. Large prefill chunks
        # keep using tiled Triton prefill rather than re-reading K/V for every Q row.
        self._alu_max_query_len = int(os.getenv("ALU_MAX_QUERY_LEN", "16"))
        if self._alu_max_query_len < 1:
            raise ValueError("ALU_MAX_QUERY_LEN must be positive")

    def _alu_ineligible_reason(self, layer, query, kv_cache, meta, output, output_scale,
                               output_block_scale):
        if self._alu_disabled:
            return "ALU_DISABLE=1"
        if self.attn_type != AttentionType.DECODER:
            return "not decoder attention"
        if meta.use_cascade:
            return "cascade attention"
        if not isinstance(meta.causal, bool):
            return "per-request causal flags require Triton"
        if self.kv_cache_dtype not in ("auto", "float16", "bfloat16", "float32"):
            return "quantized KV cache"
        if getattr(self, "_is_per_token_head_quant", False):
            return "per-token/head KV quantization"
        if output_scale is not None or output_block_scale is not None:
            return "fused output quantization"
        if self.alibi_slopes is not None or self.sinks is not None or self.use_alibi_sqrt:
            return "ALiBi or sinks use the inherited Triton path"
        if self.chunk_lookback != -1:
            return "chunk lookback"
        for name in ("mm_prefix_range_tensor", "rswa_prefix_lens", "rswa_window"):
            if getattr(meta, name, None) is not None:
                return f"unsupported metadata: {name}"
        if getattr(layer, "mm_prefix_clamp_sliding_window", False):
            return "multimodal prefix window adjustment"
        if query.dim() != 3 or not query.is_contiguous():
            return "noncontiguous or nonpacked query"
        if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return "query dtype"
        if self.head_size not in SUPPORTED_HEAD_DIMS or self.num_heads % self.num_kv_heads:
            return "head geometry"
        if self.num_heads // self.num_kv_heads not in SUPPORTED_GQA:
            return "GQA ratio"
        if kv_cache.dim() != 4 or kv_cache.shape[1] != self.num_kv_heads:
            return "cache must expose logical [blocks,Hkv,page,content] axes"
        if kv_cache.shape[-1] != 2 * self.head_size or kv_cache.dtype != query.dtype:
            return "cache content layout or dtype"
        page = kv_cache.shape[2]
        if page < 1 or page & (page - 1):
            return "non-power-of-two page"
        if not output.is_contiguous() or output.numel() != query.numel():
            return "output layout"
        return None

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return output.fill_(0)
        short_query = attn_metadata.max_query_len <= self._alu_max_query_len
        reason = self._alu_ineligible_reason(layer, query, kv_cache, attn_metadata,
                                             output, output_scale, output_block_scale)
        if not short_query or reason is not None:
            if short_query and reason is not None and self._alu_strict_decode:
                raise RuntimeError(f"ALU short-query fallback is forbidden: {reason}")
            return super().forward(layer, query, key, value, kv_cache, attn_metadata,
                                   output, output_scale, output_block_scale)
        # No B=1, Hq=3/6-only, NQ=1, or single-MTP gate. The packed offsets identify
        # every request independently. ALU handles graph padding on the device.
        cache = kv_cache.transpose(1, 2)  # A view, NOT contiguous(): preserve HND strides.
        result, _ = _C.dec(
            query, cache, cache, attn_metadata.block_table, attn_metadata.seq_lens,
            None, None, None, None, False, self.scale,
            self.sliding_window[0] + 1 if self.sliding_window[0] >= 0 else -1, 0,
            kv_row=0, v_off=self.head_size,
            query_start_loc=attn_metadata.query_start_loc,
            causal=attn_metadata.causal, window_right=self.sliding_window[1],
            softcap=self.logits_soft_cap, output=output.view_as(query))
        return output
