"""Lab 8 -- The full engine: prefix caching + chunked prefill + preemption.

Run:  python3 -m mini_vllm.examples.lab8_full_engine

Six requests share a prefix, the token budget is small (chunked prefill) and
the KV pool is tiny (forcing recompute preemption). The step trace shows the
scheduler at work; at the end every output is checked against plain
reference greedy decoding.
"""

import torch

from mini_vllm import EngineConfig, LLMEngine, ModelConfig, SamplingParams
from mini_vllm.trace import banner, format_scheduler_output


def reference_greedy(model, prompt, n):
    toks = list(prompt)
    for _ in range(n):
        toks.append(int(model.forward_reference(torch.tensor(toks))[-1].argmax()))
    return toks[len(prompt):]


def main():
    banner("Lab 8: LLMEngine end to end (block_size=4, 16 blocks, budget 12)")
    engine = LLMEngine(
        ModelConfig(),
        EngineConfig(block_size=4, num_gpu_blocks=16, max_num_seqs=6,
                     max_num_batched_tokens=12, enable_prefix_caching=True),
    )
    shared = [10, 20, 30, 40, 50, 60, 70, 80]
    prompts = [shared + [i, i + 1] for i in range(6)]
    sp = SamplingParams(max_tokens=12)
    ids = [engine.add_request(p, sp, request_id=f"r{i}") for i, p in enumerate(prompts)]

    step = 0
    while engine.has_unfinished_requests():
        engine.step()
        so = engine.last_scheduler_output
        free = engine.block_pool.get_num_free_blocks()
        print(format_scheduler_output(so, step) + f"  free_blocks={free}")
        step += 1

    print(f"steps={engine.num_steps}  preemptions={engine.scheduler.num_preemptions}  "
          f"prefix-cache hit rate={engine.kv_cache_manager.prefix_cache_hit_rate:.0%}")
    all_ok = True
    for rid, p in zip(ids, prompts):
        out = engine.requests[rid].output_token_ids
        ok = out == reference_greedy(engine.model, p, 12)
        all_ok &= ok
        print(f"  {rid}: {out}  == reference: {ok}")
    print("ALL MATCH:", all_ok)


if __name__ == "__main__":
    main()
