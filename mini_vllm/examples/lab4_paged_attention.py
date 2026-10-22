"""Lab 4 -- reshape_and_cache + paged_attention == dense attention.

Run:  python3 -m mini_vllm.examples.lab4_paged_attention

Two requests, their K/V scattered over NON-contiguous physical blocks of one
shared kv_cache tensor. Paged attention must give exactly the same output as
ordinary dense causal attention computed per request.
"""

import torch

from mini_vllm.attention import AttentionMetadata, paged_attention, reshape_and_cache
from mini_vllm.trace import banner, format_metadata


def dense_causal(q, k, v, scale):
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    T = q.shape[0]
    s = torch.einsum("qhd,khd->hqk", q, k) * scale
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    return torch.einsum("hqk,khd->qhd", s.softmax(-1), v)


def main():
    banner("Lab 4: paged attention vs dense attention")
    torch.manual_seed(0)
    bs, Hq, Hkv, d, num_blocks = 4, 4, 2, 16, 12
    kv_cache = torch.zeros(2, num_blocks, bs, Hkv, d)
    print("kv_cache shape [2, num_blocks, block_size, Hkv, d] =", tuple(kv_cache.shape))

    lens = [6, 9]
    tables = [[7, 2], [0, 11, 5]]                 # deliberately scattered
    qs = [torch.randn(n, Hq, d) for n in lens]
    ks = [torch.randn(n, Hkv, d) for n in lens]
    vs = [torch.randn(n, Hkv, d) for n in lens]

    slot_mapping = [t[p // bs] * bs + p % bs for t, n in zip(tables, lens) for p in range(n)]
    md = AttentionMetadata(
        query_start_loc=torch.tensor([0, lens[0], lens[0] + lens[1]]),
        seq_lens=torch.tensor(lens),
        block_table=torch.tensor([tables[0] + [0], tables[1]]),   # pad row 0 with block 0
        slot_mapping=torch.tensor(slot_mapping),
    )
    print(format_metadata(md))

    reshape_and_cache(torch.cat(ks), torch.cat(vs), kv_cache, md.slot_mapping)
    scale = d ** -0.5
    out = paged_attention(torch.cat(qs), kv_cache, md, scale)
    ref = torch.cat([dense_causal(q, k, v, scale) for q, k, v in zip(qs, ks, vs)])
    print(f"output shape {tuple(out.shape)}, max |paged - dense| = {(out - ref).abs().max():.2e}")
    print("allclose:", torch.allclose(out, ref, atol=1e-6))


if __name__ == "__main__":
    main()
