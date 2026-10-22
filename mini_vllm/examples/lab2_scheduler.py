"""Lab 2 -- Request + Scheduler: one token budget for prefill and decode.

Run:  python3 -m mini_vllm.examples.lab2_scheduler

No model here: a fake runner "samples" token 0 whenever a request's scheduled
chunk reaches the end of its sequence. Watch how the budget of 8 tokens per
step is shared: running requests first, long prompts get chunked.
"""

from mini_vllm.block_pool import BlockPool
from mini_vllm.config import EngineConfig
from mini_vllm.kv_cache_manager import KVCacheManager
from mini_vllm.request import Request
from mini_vllm.sampling_params import SamplingParams
from mini_vllm.scheduler import Scheduler
from mini_vllm.trace import banner, format_scheduler_output


def fake_execute(so):
    sampled = {}
    for req in so.scheduled_new_reqs + so.scheduled_cached_reqs:
        if req.num_computed_tokens + so.num_scheduled_tokens[req.request_id] == req.num_tokens:
            sampled[req.request_id] = 0
    return sampled


def main():
    banner("Lab 2: Scheduler.schedule() with max_num_batched_tokens=8")
    ec = EngineConfig(block_size=4, num_gpu_blocks=64, max_num_batched_tokens=8)
    kv = KVCacheManager(BlockPool(ec.num_gpu_blocks, False), ec.block_size, enable_caching=False)
    scheduler = Scheduler(ec, kv)
    scheduler.add_request(Request("A", list(range(5)), SamplingParams(max_tokens=3)))
    scheduler.add_request(Request("B", list(range(12)), SamplingParams(max_tokens=2)))
    scheduler.add_request(Request("C", list(range(3)), SamplingParams(max_tokens=2)))

    step = 0
    while scheduler.has_unfinished_requests():
        so = scheduler.schedule()
        finished = scheduler.update_from_output(so, fake_execute(so))
        line = format_scheduler_output(so, step)
        if finished:
            line += f"  finished={[r.request_id for r in finished]}"
        print(line)
        step += 1
    print("Every step's total <= 8; B's 12-token prompt was split into chunks.")


if __name__ == "__main__":
    main()
