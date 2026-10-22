"""Lab 1 -- Why a KV cache? Naive O(T^2) generation vs. cached generation.

Run:  python3 -m mini_vllm.examples.lab1_kv_cache

Naive decoding re-runs the whole sequence through the model for every new
token. With a KV cache, the K/V of old tokens are stored, so each step only
feeds ONE new token. Both must produce identical tokens.
"""

import torch

from mini_vllm.attention import AttentionMetadata
from mini_vllm.config import ModelConfig
from mini_vllm.model import TinyLlama
from mini_vllm.trace import banner


def naive_generate(model, prompt, max_tokens):
    tokens, work = list(prompt), 0
    for _ in range(max_tokens):
        logits = model.forward_reference(torch.tensor(tokens))  # recompute EVERYTHING
        work += len(tokens)
        tokens.append(int(logits[-1].argmax()))
    return tokens[len(prompt):], work


def cached_generate(model, prompt, max_tokens, block_size=4):
    cfg = model.config
    max_len = len(prompt) + max_tokens
    num_blocks = -(-max_len // block_size)
    kv_caches = [torch.zeros(2, num_blocks, block_size, cfg.num_kv_heads, cfg.head_dim)
                 for _ in range(cfg.num_layers)]
    block_table = torch.arange(num_blocks).unsqueeze(0)  # one request owning blocks 0..n-1
    tokens, work, start = list(prompt), 0, 0
    for _ in range(max_tokens):
        new = tokens[start:]                              # prompt first, then 1 token per step
        positions = torch.arange(start, len(tokens))
        md = AttentionMetadata(
            query_start_loc=torch.tensor([0, len(new)]),
            seq_lens=torch.tensor([len(tokens)]),
            block_table=block_table,
            slot_mapping=positions.clone(),               # contiguous blocks: slot == position
        )
        hidden = model.forward(torch.tensor(new), positions, kv_caches, md)
        work += len(new)
        start = len(tokens)
        tokens.append(int(model.compute_logits(hidden[-1:]).argmax()))
    return tokens[len(prompt):], work


def main():
    banner("Lab 1: reference forward, naive generation vs. KV cache")
    model = TinyLlama(ModelConfig())
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyLlama: {model.config.num_layers} layers, hidden={model.config.hidden_size}, "
          f"{n_params:,} parameters")
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 2, 3, 4]
    logits = model.forward_reference(torch.tensor(prompt))
    print(f"forward_reference({len(prompt)} tokens) -> logits {tuple(logits.shape)}")

    print("\n max_tokens | naive tokens processed | cached tokens processed")
    for max_tokens in (4, 16, 64):
        out_naive, w_naive = naive_generate(model, prompt, max_tokens)
        out_cache, w_cache = cached_generate(model, prompt, max_tokens)
        assert out_naive == out_cache
        print(f" {max_tokens:>10} | {w_naive:>22} | {w_cache:>23}")
    print("\nfirst 12 generated tokens:", out_cache[:12])
    print("naive == cached for every run: True  (O(T^2) vs O(T) tokens of work)")


if __name__ == "__main__":
    main()
