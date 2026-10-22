"""Paged attention in pure PyTorch (mirrors the V1 attention backends).

KV cache layout (one tensor per layer, same as vLLM V1's FlashAttention backend):

    kv_cache: [2, num_blocks, block_size, num_kv_heads, head_dim]
               ^ 0 = keys, 1 = values

Metadata (same idea as FlashAttention's ``flash_attn_varlen_func``): all
requests' new tokens are concatenated into ONE flat batch of N tokens, no
padding. Four tensors describe it:

    query_start_loc [B+1]  request b's new tokens are rows query_start_loc[b] : query_start_loc[b+1]
    seq_lens        [B]    total length of request b after this step (context + new tokens)
    block_table     [B, M] physical block ids of request b (padded with 0)
    slot_mapping    [N]    where token i's K/V is written: block_id * block_size + offset

Example (block_size=4): request A decodes 1 token at position 9 and request B
prefills 3 tokens -> N=4, query_start_loc=[0,1,4], seq_lens=[10,3].
"""

from dataclasses import dataclass

import torch


@dataclass
class AttentionMetadata:
    query_start_loc: torch.Tensor  # LongTensor [B+1]
    seq_lens: torch.Tensor         # LongTensor [B]
    block_table: torch.Tensor      # LongTensor [B, max_blocks]
    slot_mapping: torch.Tensor     # LongTensor [N]

    @property
    def num_reqs(self) -> int:
        return self.seq_lens.shape[0]

    @property
    def num_actual_tokens(self) -> int:
        return self.slot_mapping.shape[0]


def reshape_and_cache(
    key: torch.Tensor,           # [N, Hkv, d]  K of the new tokens
    value: torch.Tensor,         # [N, Hkv, d]  V of the new tokens
    kv_cache: torch.Tensor,      # [2, num_blocks, block_size, Hkv, d]
    slot_mapping: torch.Tensor,  # [N]
) -> None:
    """Scatter new K/V into their slots (vLLM: ``reshape_and_cache_flash`` CUDA op).

    A slot is a flat index over (block, offset). Negative slots mean "padding,
    do not write" (vLLM uses -1 for padded CUDA-graph tokens).
    """
    block_size = kv_cache.shape[2]
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    block_idx = slots // block_size
    block_offset = slots % block_size
    kv_cache[0, block_idx, block_offset] = key[valid]
    kv_cache[1, block_idx, block_offset] = value[valid]


def paged_attention(
    query: torch.Tensor,           # [N, Hq, d]
    kv_cache: torch.Tensor,        # [2, num_blocks, block_size, Hkv, d]
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:                 # [N, Hq, d]
    """Causal attention of every new token over its request's cached K/V.

    Pure-PyTorch reference: for each request, GATHER its blocks through the
    block table into a contiguous [seq_len, Hkv, d] K and V, then do ordinary
    masked softmax attention. A real kernel (FlashAttention / FlashInfer)
    performs the same gather block by block inside on-chip memory.
    """
    block_size = kv_cache.shape[2]
    num_heads = query.shape[1]
    num_kv_heads = kv_cache.shape[3]
    group = num_heads // num_kv_heads  # GQA: query heads per KV head
    output = torch.empty_like(query)

    for b in range(metadata.num_reqs):
        q_start = int(metadata.query_start_loc[b])
        q_end = int(metadata.query_start_loc[b + 1])
        seq_len = int(metadata.seq_lens[b])
        q_len = q_end - q_start
        num_blocks = (seq_len + block_size - 1) // block_size

        # 1) Gather this request's K/V through its block table.
        block_ids = metadata.block_table[b, :num_blocks]
        k = kv_cache[0, block_ids].reshape(-1, num_kv_heads, kv_cache.shape[-1])[:seq_len]
        v = kv_cache[1, block_ids].reshape(-1, num_kv_heads, kv_cache.shape[-1])[:seq_len]
        # 2) GQA: each KV head serves `group` query heads.
        k = k.repeat_interleave(group, dim=1)  # [seq_len, Hq, d]
        v = v.repeat_interleave(group, dim=1)

        # 3) Causal mask: the new tokens are the LAST q_len positions of the sequence.
        q = query[q_start:q_end]                                   # [q_len, Hq, d]
        q_pos = torch.arange(seq_len - q_len, seq_len).unsqueeze(1)  # [q_len, 1]
        k_pos = torch.arange(seq_len).unsqueeze(0)                   # [1, seq_len]
        mask = k_pos <= q_pos                                        # [q_len, seq_len]

        scores = torch.einsum("qhd,khd->hqk", q, k) * scale          # [Hq, q_len, seq_len]
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        output[q_start:q_end] = torch.einsum("hqk,khd->qhd", probs, v)
    return output
