"""Lab 5 -- Prefix caching with block hashes, and parallel sampling as shared prefixes.

Run:  python3 -m mini_vllm.examples.lab5_prefix_caching

Part 1: four chat requests share a 16-token "system prompt" (4 full blocks).
        The first request computes it; the others find its blocks by hash.
Part 2: parallel sampling (n=3) = three requests with the SAME prompt and
        different seeds. They share the prompt's full blocks (ref_cnt=3) and
        only diverge in their own tail blocks.
"""

from mini_vllm import EngineConfig, LLMEngine, SamplingParams
from mini_vllm.trace import banner, format_block_table


SYSTEM = list(range(200, 216))                       # 16 tokens = 4 blocks of 4
QUESTIONS = [[1, 2, 3], [4, 5, 6, 7], [8, 9], [10, 11, 12, 13, 14]]


def run_chat(enable_prefix_caching):
    engine = LLMEngine(engine_config=EngineConfig(enable_prefix_caching=enable_prefix_caching))
    computed = []
    for q in QUESTIONS:                              # one after another, like a chat service
        before = engine.kv_cache_manager.num_hit_tokens
        engine.generate([SYSTEM + q], SamplingParams(max_tokens=4))
        hit = engine.kv_cache_manager.num_hit_tokens - before
        computed.append((len(SYSTEM + q), hit))
    return computed


def main():
    banner("Lab 5a: prefix caching across requests")
    print(" request | prompt tokens | cache-hit tokens | prefill computed")
    for i, (n, hit) in enumerate(run_chat(True)):
        print(f" {i:>7} | {n:>13} | {hit:>16} | {n - hit:>16}")
    no_cache = sum(n for n, _ in run_chat(False))
    with_cache = sum(n - h for n, h in run_chat(True))
    print(f"prefill tokens computed: {no_cache} without cache -> {with_cache} with cache")

    banner("Lab 5b: parallel sampling n=3 = 3 requests sharing a prefix")
    engine = LLMEngine()
    prompt = SYSTEM + [42, 43, 44]                   # 19 tokens -> 4 full blocks + 1 partial
    ids = [engine.add_request(prompt, SamplingParams(max_tokens=6, temperature=1.0, seed=s),
                              request_id=f"s{s}") for s in range(3)]
    engine.step()                                    # one step: all three prefilled
    print("block tables after the first step (rc = ref_cnt):")
    print(format_block_table(engine.kv_cache_manager, ids))
    while engine.has_unfinished_requests():
        engine.step()
    for rid in ids:
        print(f"  {rid}: {engine.requests[rid].output_token_ids}")
    print(f"prefix-cache hit rate: {engine.kv_cache_manager.prefix_cache_hit_rate:.0%}")


if __name__ == "__main__":
    main()
