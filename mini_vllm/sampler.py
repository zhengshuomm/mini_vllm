"""Token sampling (mirrors ``vllm/v1/sample/sampler.py``, greedy + temperature only)."""

from typing import List, Optional

import torch

from .sampling_params import SamplingParams


def sample(
    logits: torch.Tensor,                          # [B, V], one row per request
    sampling_params: List[SamplingParams],         # len B
    generators: List[Optional[torch.Generator]],   # len B; None = global RNG
) -> torch.Tensor:                                 # LongTensor [B]
    """Pick one next token per row.

    temperature == 0  -> argmax (greedy, deterministic)
    temperature  > 0  -> sample from softmax(logits / temperature); a per-request
                         ``torch.Generator`` (seeded from SamplingParams.seed)
                         makes the draw reproducible regardless of batch mates.
    """
    out = torch.empty(logits.shape[0], dtype=torch.long)
    for i, (row, params, gen) in enumerate(zip(logits, sampling_params, generators)):
        if params.temperature == 0.0:
            out[i] = int(torch.argmax(row))
        else:
            probs = torch.softmax(row / params.temperature, dim=-1)
            out[i] = int(torch.multinomial(probs, num_samples=1, generator=gen))
    return out
