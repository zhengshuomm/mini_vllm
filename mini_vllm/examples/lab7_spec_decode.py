"""Lab 7 -- Speculative decoding: n-gram drafts + rejection sampling.

Run:  python3 -m mini_vllm.examples.lab7_spec_decode

Part 1 (greedy): propose k=3 tokens by n-gram lookup, verify all of them with
ONE target forward pass, keep the accepted prefix + 1 extra token. The output
must equal plain greedy decoding, but needs fewer target forward passes.
Part 2 (stochastic): rejection sampling keeps the target distribution exactly.
"""

import torch

from mini_vllm.config import ModelConfig
from mini_vllm.model import TinyLlama
from mini_vllm.spec_decode import NgramProposer, rejection_sample
from mini_vllm.trace import banner


def greedy(model, prompt, max_tokens):
    toks = list(prompt)
    for _ in range(max_tokens):
        toks.append(int(model.forward_reference(torch.tensor(toks))[-1].argmax()))
    return toks[len(prompt):], max_tokens            # one forward pass per token


def speculative(model, prompt, max_tokens, proposer):
    toks, passes, proposed, accepted = list(prompt), 0, 0, 0
    while len(toks) - len(prompt) < max_tokens:
        draft = proposer.propose(toks)
        logits = model.forward_reference(torch.tensor(toks + draft))   # ONE pass verifies all
        passes += 1
        target_logits = logits[len(toks) - 1:]       # rows predicting d_1..d_k and the bonus
        new = rejection_sample(draft, target_logits)
        proposed += len(draft)
        accepted += len(new) - 1
        toks.extend(new)
    return toks[len(prompt):len(prompt) + max_tokens], passes, proposed, accepted


def main():
    banner("Lab 7a: n-gram speculative decoding (greedy)")
    model = TinyLlama(ModelConfig())
    prompt = [58, 179, 109, 241, 7, 3, 58, 179, 109, 241, 7]
    ref, ref_passes = greedy(model, prompt, 32)
    out, passes, proposed, accepted = speculative(model, prompt, 32, NgramProposer(n=2, k=3))
    print("greedy output :", ref)
    print("spec output   :", out)
    print(f"identical: {out == ref}")
    print(f"target forward passes: {ref_passes} (greedy) -> {passes} (speculative)")
    print(f"draft tokens proposed {proposed}, accepted {accepted} "
          f"({accepted / max(proposed, 1):.0%} acceptance)")

    banner("Lab 7b: stochastic rejection sampling keeps the target distribution")
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.2])                 # target distribution
    target_logits = torch.log(torch.stack([p, p]))    # row 0: verify draft, row 1: bonus
    counts = torch.zeros(3)
    trials = 20000
    for _ in range(trials):
        counts[rejection_sample([1], target_logits, temperature=1.0, generator=g)[0]] += 1
    print("draft always proposes token 1 (one-hot q)")
    print("target p        :", [round(x, 3) for x in p.tolist()])
    print("empirical first :", [round(x, 3) for x in (counts / trials).tolist()])


if __name__ == "__main__":
    main()
