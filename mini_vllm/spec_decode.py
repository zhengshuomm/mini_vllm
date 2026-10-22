"""Speculative decoding: n-gram drafts + rejection sampling
(mirrors ``vllm/v1/spec_decode/ngram_proposer.py`` and ``vllm/v1/sample/rejection_sampler.py``).

Idea: decoding is memory-bound, so verifying k guessed tokens in ONE forward
pass costs about the same as generating 1 token. If the guesses are good we
emit several tokens per forward pass.

* ``NgramProposer`` guesses for free (no draft model): if the last n tokens
  appeared earlier in the sequence, propose the k tokens that followed them
  ("prompt lookup decoding").
* ``rejection_sample`` decides which guesses to keep so that the output
  distribution is EXACTLY the target model's distribution. With greedy
  decoding this reduces to "keep guesses while they equal the target argmax".

In vLLM V1 the k draft tokens are scheduled like any other tokens: a request
with k spec tokens consumes 1 + k of the shared token budget.
"""

from typing import List, Optional

import torch


class NgramProposer:
    def __init__(self, n: int = 2, k: int = 3) -> None:
        self.n = n  # length of the suffix pattern to look up
        self.k = k  # max number of draft tokens to propose

    def propose(self, token_ids: List[int]) -> List[int]:
        """Find the most recent EARLIER occurrence of the last n tokens and
        return (up to) k tokens that followed it; [] if there is no match.

        vLLM's NgramProposer does the same with a KMP-style search and tries
        pattern lengths from max_n down to min_n.
        """
        n, k = self.n, self.k
        if len(token_ids) <= n:
            return []
        pattern = token_ids[-n:]
        # Scan right-to-left, excluding the suffix itself.
        for start in range(len(token_ids) - n - 1, -1, -1):
            if token_ids[start:start + n] == pattern:
                follow = token_ids[start + n:start + n + k]
                return list(follow)
        return []


def rejection_sample(
    draft_token_ids: List[int],               # k proposed tokens
    target_logits: torch.Tensor,              # [k+1, V]: target logits at the k draft positions + 1 bonus
    temperature: float = 0.0,
    draft_probs: Optional[torch.Tensor] = None,  # [k, V] draft-model probs; None = n-gram (one-hot)
    generator: Optional[torch.Generator] = None,
) -> List[int]:
    """Return the accepted draft prefix plus ONE extra token (1..k+1 tokens).

    Row i of ``target_logits`` is the target model's prediction for the token
    AFTER position i of [last_token, d_1, ..., d_k].

    Greedy (temperature == 0): accept d_i while d_i == argmax(row i); at the
    first mismatch emit argmax(row i) (the correction) and stop. If all k are
    accepted, also emit argmax(row k) (the bonus token). Output == plain greedy.

    Stochastic: accept d_i with probability min(1, p(d_i) / q(d_i)); on reject
    sample from normalize(max(p - q, 0)). This keeps the output distribution
    exactly p (Leviathan et al. 2023; Chen et al. 2023).
    """
    k = len(draft_token_ids)
    out: List[int] = []
    if temperature == 0.0:
        for i, d in enumerate(draft_token_ids):
            t = int(torch.argmax(target_logits[i]))
            out.append(t)          # either the accepted draft (t == d) or the correction
            if t != d:
                return out
        out.append(int(torch.argmax(target_logits[k])))  # bonus token
        return out

    p_all = torch.softmax(target_logits / temperature, dim=-1)
    for i, d in enumerate(draft_token_ids):
        p = p_all[i]
        if draft_probs is None:          # n-gram draft = deterministic = one-hot q
            q = torch.zeros_like(p)
            q[d] = 1.0
        else:
            q = draft_probs[i]
        accept_prob = min(1.0, float(p[d] / q[d])) if q[d] > 0 else 0.0
        u = float(torch.rand(1, generator=generator))
        if u < accept_prob:
            out.append(d)
            continue
        residual = torch.clamp(p - q, min=0.0)
        residual = residual / residual.sum()
        out.append(int(torch.multinomial(residual, 1, generator=generator)))
        return out
    out.append(int(torch.multinomial(p_all[k], 1, generator=generator)))  # bonus token
    return out
