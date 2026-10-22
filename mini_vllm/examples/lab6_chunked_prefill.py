"""Lab 6 -- Chunked prefill: one flat batch mixing decodes and prompt chunks.

Run:  python3 -m mini_vllm.examples.lab6_chunked_prefill

Request A is already decoding when a 13-token prompt B arrives. With a budget
of 8 tokens per step, B is split into chunks that ride along with A's decode
tokens. We print the FlashAttention-style metadata of every mixed step.
"""

import torch

from mini_vllm import EngineConfig, LLMEngine, SamplingParams
from mini_vllm.trace import banner, format_metadata, format_scheduler_output


def reference_greedy(model, prompt, n):
    toks = list(prompt)
    for _ in range(n):
        toks.append(int(model.forward_reference(torch.tensor(toks))[-1].argmax()))
    return toks[len(prompt):]


def main():
    banner("Lab 6: chunked prefill, max_num_batched_tokens=8")
    engine = LLMEngine(engine_config=EngineConfig(max_num_batched_tokens=8, enable_prefix_caching=False))
    sp = SamplingParams(max_tokens=6)
    engine.add_request([1, 2, 3], sp, request_id="A")
    engine.step()                                    # A: prefill 3 tokens, samples 1
    engine.add_request(list(range(100, 113)), sp, request_id="B")

    sched, runner, kv = engine.scheduler, engine.model_runner, engine.kv_cache_manager
    for step in range(1, 4):
        so = sched.schedule()
        input_ids, positions, md, logits_indices = runner.prepare_inputs(so, kv)
        print(format_scheduler_output(so, step))
        print(f"  positions       = {positions.tolist()}")
        print(format_metadata(md))
        print(f"  logits_indices  = {logits_indices.tolist()}")
        sampled = runner.execute_model(so, kv)
        note = "" if "B" in sampled else "   (B's chunk did not reach its end: no token)"
        print(f"  sampled         = {sampled}{note}")
        sched.update_from_output(so, sampled)

    while engine.has_unfinished_requests():
        engine.step()
    for rid, prompt in (("A", [1, 2, 3]), ("B", list(range(100, 113)))):
        ok = engine.requests[rid].output_token_ids == reference_greedy(engine.model, prompt, 6)
        print(f"{rid} output == reference greedy: {ok}")


if __name__ == "__main__":
    main()
