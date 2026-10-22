import unittest

import torch

from mini_vllm import EngineConfig, LLMEngine, ModelConfig, SamplingParams
from mini_vllm.attention import AttentionMetadata, paged_attention, reshape_and_cache
from mini_vllm.model import TinyLlama
from mini_vllm.spec_decode import NgramProposer, rejection_sample


def reference_greedy(model, prompt, max_tokens):
    toks = list(prompt)
    for _ in range(max_tokens):
        logits = model.forward_reference(torch.tensor(toks))
        toks.append(int(torch.argmax(logits[-1])))
    return toks[len(prompt):]


class TestPagedAttention(unittest.TestCase):
    def test_paged_equals_dense(self):
        torch.manual_seed(0)
        bs, Hq, Hkv, d = 4, 4, 2, 8
        kv_cache = torch.zeros(2, 10, bs, Hkv, d)
        seq_len = 7
        q = torch.randn(seq_len, Hq, d)
        k = torch.randn(seq_len, Hkv, d)
        v = torch.randn(seq_len, Hkv, d)
        block_ids = [5, 2]                                 # deliberately non-contiguous
        slots = torch.tensor([block_ids[p // bs] * bs + p % bs for p in range(seq_len)])
        reshape_and_cache(k, v, kv_cache, slots)
        md = AttentionMetadata(torch.tensor([0, seq_len]), torch.tensor([seq_len]),
                               torch.tensor([block_ids]), slots)
        out = paged_attention(q, kv_cache, md, scale=d ** -0.5)
        kr, vr = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
        s = torch.einsum("qhd,khd->hqk", q, kr) * d ** -0.5
        s = s.masked_fill(~torch.ones(seq_len, seq_len, dtype=torch.bool).tril(), float("-inf"))
        dense = torch.einsum("hqk,khd->qhd", s.softmax(-1), vr)
        torch.testing.assert_close(out, dense)


class TestModel(unittest.TestCase):
    def test_paged_forward_matches_reference_logits(self):
        model = TinyLlama(ModelConfig())
        cfg = model.config
        toks = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5])
        ref = model.forward_reference(toks)
        kv = [torch.zeros(2, 8, 4, cfg.num_kv_heads, cfg.head_dim) for _ in range(cfg.num_layers)]
        block_ids = [6, 0, 3]
        T = len(toks)
        slots = torch.tensor([block_ids[p // 4] * 4 + p % 4 for p in range(T)])
        # Prefill the first 6 tokens, then 3 more in a second "chunk".
        for lo, hi in [(0, 6), (6, T)]:
            md = AttentionMetadata(torch.tensor([0, hi - lo]), torch.tensor([hi]),
                                   torch.tensor([block_ids]), slots[lo:hi])
            h = model.forward(toks[lo:hi], torch.arange(lo, hi), kv, md)
            torch.testing.assert_close(model.compute_logits(h), ref[lo:hi], rtol=1e-4, atol=1e-5)


class TestEngineEquivalence(unittest.TestCase):
    """The headline test: paged engine == plain reference decoding."""

    def test_greedy_equivalence_with_prefix_chunking_and_preemption(self):
        shared = [10, 20, 30, 40, 50, 60, 70, 80, 90]      # 2 full blocks + 1 token shared
        prompts = [shared + [i, i + 1, i + 2] for i in range(6)]
        prompts += [[5, 6, 7], list(range(100, 121))]      # short + long (chunked) prompt
        engine = LLMEngine(
            ModelConfig(),
            EngineConfig(block_size=4, num_gpu_blocks=24, max_num_seqs=8,
                         max_num_batched_tokens=10, enable_prefix_caching=True),
        )
        sp = SamplingParams(max_tokens=20)
        ids = [engine.add_request(p, sp) for p in prompts]
        saw_chunk = saw_preempt = False
        while engine.has_unfinished_requests():
            engine.step()
            so = engine.last_scheduler_output
            saw_preempt |= bool(so.preempted_req_ids)
            for rid, n in so.num_scheduled_tokens.items():
                req = engine.requests[rid]
                saw_chunk |= 1 < n < req.num_prompt_tokens
        outs = [engine.requests[r].output_token_ids for r in ids]

        self.assertGreaterEqual(len(prompts), 6)
        self.assertTrue(saw_chunk, "expected chunked prefill")
        self.assertTrue(saw_preempt, "expected at least one preemption")
        self.assertGreater(engine.scheduler.num_preemptions, 0)
        self.assertGreater(engine.kv_cache_manager.num_hit_tokens, 0, "expected prefix-cache hits")
        for p, out in zip(prompts, outs):
            self.assertEqual(out, reference_greedy(engine.model, p, 20))
        # All blocks returned to the pool at the end.
        self.assertEqual(engine.block_pool.get_num_free_blocks(), 24)

    def test_stop_token_and_seeded_sampling(self):
        engine = LLMEngine()
        ref = reference_greedy(engine.model, [1, 2, 3], 8)
        out = engine.generate([[1, 2, 3]], SamplingParams(max_tokens=8, stop_token_ids=(ref[2],)))[0]
        self.assertEqual(out, ref[: ref.index(ref[2]) + 1])
        sp = SamplingParams(max_tokens=10, temperature=1.0, seed=123)
        a = LLMEngine().generate([[4, 5, 6]], sp)[0]
        b = LLMEngine(engine_config=EngineConfig(max_num_batched_tokens=2)).generate([[4, 5, 6], [9, 9]], sp)[0]
        self.assertEqual(a, b)  # same seed -> same tokens, independent of batching/chunking


class TestSpecDecode(unittest.TestCase):
    def test_ngram_proposer(self):
        p = NgramProposer(n=2, k=3)
        self.assertEqual(p.propose([1, 2, 3, 4, 5, 1, 2]), [3, 4, 5])
        self.assertEqual(p.propose([1, 2, 3]), [])

    def test_greedy_rejection(self):
        logits = torch.full((4, 10), -1.0)
        for i, t in enumerate([3, 4, 9, 6]):
            logits[i, t] = 1.0
        self.assertEqual(rejection_sample([3, 4, 5], logits), [3, 4, 9])    # 2 accepted + correction
        self.assertEqual(rejection_sample([3, 4, 9], logits), [3, 4, 9, 6])  # all + bonus

    def test_stochastic_rejection_preserves_target(self):
        g = torch.Generator().manual_seed(0)
        target = torch.log(torch.tensor([[0.5, 0.3, 0.2], [1 / 3, 1 / 3, 1 / 3]]))
        counts = torch.zeros(3)
        for _ in range(4000):
            counts[rejection_sample([1], target, temperature=1.0, generator=g)[0]] += 1
        torch.testing.assert_close(counts / counts.sum(), torch.tensor([0.5, 0.3, 0.2]), atol=0.03, rtol=0)


if __name__ == "__main__":
    unittest.main()
