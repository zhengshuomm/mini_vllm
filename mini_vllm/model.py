"""TinyLlama: a 2-layer Llama-architecture decoder (mirrors ``vllm/model_executor/models/llama.py``).

Same building blocks as Llama-3 / Qwen2, just tiny and randomly initialised:
RMSNorm -> attention with RoPE and GQA -> residual -> RMSNorm -> SwiGLU MLP -> residual,
final RMSNorm, and an lm_head tied to the embedding matrix.

It has TWO forward paths that must agree:

* ``forward_reference(token_ids)`` -- textbook full causal attention over one
  sequence, no cache. Ground truth for every test.
* ``forward(input_ids, positions, kv_caches, attn_metadata)`` -- the vLLM way:
  a flat batch of new tokens from many requests, K/V written into the paged
  cache with ``reshape_and_cache``, attention read back with ``paged_attention``.
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionMetadata, paged_attention, reshape_and_cache
from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE, "neox" style (rotate the two halves of each head), as in Llama."""

    def __init__(self, head_dim: int, max_position: int, base: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_position, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)                      # [max_pos, d/2]
        self.register_buffer("cos_cache", freqs.cos(), persistent=False)
        self.register_buffer("sin_cache", freqs.sin(), persistent=False)

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x: [N, H, d]; positions: [N]. Each token is rotated by ITS OWN position,
        # which is why the flat batch must carry an explicit positions tensor.
        cos = self.cos_cache[positions].unsqueeze(1)          # [N, 1, d/2]
        sin = self.sin_cache[positions].unsqueeze(1)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_size = cfg.num_heads * cfg.head_dim
        self.kv_size = cfg.num_kv_heads * cfg.head_dim
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        # One fused matmul for Q, K and V (vLLM: QKVParallelLinear).
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, cfg.hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.max_position, cfg.rope_theta)

    def _qkv(self, positions: torch.Tensor, hidden: torch.Tensor):
        q, k, v = self.qkv_proj(hidden).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        return self.rotary_emb(positions, q), self.rotary_emb(positions, k), v

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
        attn_metadata: Optional[AttentionMetadata] = None,
    ) -> torch.Tensor:
        q, k, v = self._qkv(positions, hidden)
        if kv_cache is None:
            out = self._dense_causal_attention(q, k, v)
        else:
            reshape_and_cache(k, v, kv_cache, attn_metadata.slot_mapping)  # write new K/V first
            out = paged_attention(q, kv_cache, attn_metadata, self.scale)  # then read all K/V
        return self.o_proj(out.reshape(-1, self.q_size))

    def _dense_causal_attention(self, q, k, v) -> torch.Tensor:
        """Reference: one sequence, full [T, T] causal attention, no cache."""
        group = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        T = q.shape[0]
        scores = torch.einsum("qhd,khd->hqk", q, k) * self.scale
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) )."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size)
        self.mlp = MLP(cfg)

    def forward(self, positions, hidden, kv_cache=None, attn_metadata=None):
        hidden = hidden + self.self_attn(positions, self.input_layernorm(hidden), kv_cache, attn_metadata)
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class TinyLlama(nn.Module):
    def __init__(self, cfg: Optional[ModelConfig] = None) -> None:
        super().__init__()
        cfg = cfg or ModelConfig()
        assert cfg.hidden_size == cfg.num_heads * cfg.head_dim
        assert cfg.num_heads % cfg.num_kv_heads == 0
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size)
        self._init_weights(cfg.seed)
        self.eval()

    @torch.no_grad()
    def _init_weights(self, seed: int) -> None:
        """Deterministic random weights: same seed -> same model on every machine.

        Embeddings use std 0.02 (as real LLM inits do) and linear layers
        std 1/sqrt(fan_in). With a tied lm_head, a large embedding would make
        the model just repeat its input token; small embeddings let the layers
        dominate, so even an untrained model produces varied token streams.
        """
        g = torch.Generator().manual_seed(seed)
        self.embed_tokens.weight.normal_(0.0, 0.02, generator=g)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.normal_(0.0, 1.0 / math.sqrt(module.in_features), generator=g)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward_reference(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Plain full causal forward over ONE sequence: [T] -> logits [T, V]."""
        positions = torch.arange(token_ids.shape[0])
        hidden = self.embed_tokens(token_ids)
        for layer in self.layers:
            hidden = layer(positions, hidden)
        return self.compute_logits(self.norm(hidden))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,           # [N] new tokens of ALL scheduled requests, concatenated
        positions: torch.Tensor,           # [N] position of each token inside its own request
        kv_caches: List[torch.Tensor],     # one paged KV tensor per layer
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:                     # [N, D] final hidden states
        hidden = self.embed_tokens(input_ids)
        for layer, kv_cache in zip(self.layers, kv_caches):
            hidden = layer(positions, hidden, kv_cache, attn_metadata)
        return self.norm(hidden)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tied lm_head: logits = hidden @ E^T."""
        return hidden @ self.embed_tokens.weight.t()
