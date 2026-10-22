import unittest

from mini_vllm.block_pool import BlockPool
from mini_vllm.config import EngineConfig
from mini_vllm.kv_cache_manager import KVCacheManager
from mini_vllm.request import Request, RequestStatus
from mini_vllm.sampling_params import SamplingParams
from mini_vllm.scheduler import Scheduler


def make_scheduler(**kw):
    ec = EngineConfig(**kw)
    mgr = KVCacheManager(BlockPool(ec.num_gpu_blocks, ec.enable_prefix_caching), ec.block_size,
                         ec.enable_prefix_caching)
    return Scheduler(ec, mgr)


def fake_runner(so):
    """Pretend to run the model: every request whose chunk finishes its sequence samples token 7."""
    out = {}
    for req in so.scheduled_new_reqs + so.scheduled_cached_reqs:
        if req.num_computed_tokens + so.num_scheduled_tokens[req.request_id] == req.num_tokens:
            out[req.request_id] = 7
    return out


class TestScheduler(unittest.TestCase):
    def test_token_budget_and_chunked_prefill(self):
        s = make_scheduler(max_num_batched_tokens=8, num_gpu_blocks=64, enable_prefix_caching=False)
        s.add_request(Request("a", list(range(10)), SamplingParams(max_tokens=3)))
        s.add_request(Request("b", list(range(100, 105)), SamplingParams(max_tokens=3)))
        so = s.schedule()
        self.assertEqual(so.num_scheduled_tokens, {"a": 8})          # a is chunked: 8 of 10
        s.update_from_output(so, fake_runner(so))
        so = s.schedule()
        # a finishes its prompt (2 tokens), b gets the remaining 6 -> min(5, 6) = 5
        self.assertEqual(so.num_scheduled_tokens, {"a": 2, "b": 5})
        s.update_from_output(so, fake_runner(so))
        so = s.schedule()
        self.assertEqual(so.num_scheduled_tokens, {"a": 1, "b": 1})  # both decoding
        for _ in range(10):
            self.assertLessEqual(so.total_num_scheduled_tokens, 8)
            s.update_from_output(so, fake_runner(so))
            if not s.has_unfinished_requests():
                break
            so = s.schedule()
        self.assertFalse(s.has_unfinished_requests())

    def test_running_first_then_waiting(self):
        s = make_scheduler(max_num_batched_tokens=4, enable_prefix_caching=False)
        s.add_request(Request("a", [1, 2, 3], SamplingParams(max_tokens=5)))
        so = s.schedule()
        s.update_from_output(so, fake_runner(so))
        s.add_request(Request("b", list(range(20)), SamplingParams(max_tokens=5)))
        so = s.schedule()
        self.assertEqual(list(so.num_scheduled_tokens.items()), [("a", 1), ("b", 3)])

    def test_max_num_seqs(self):
        s = make_scheduler(max_num_seqs=2, max_num_batched_tokens=100)
        for i in range(3):
            s.add_request(Request(str(i), [i] * 3))
        so = s.schedule()
        self.assertEqual(len(so.num_scheduled_tokens), 2)
        self.assertEqual(len(s.waiting), 1)

    def test_preempts_last_running_request(self):
        # 4 blocks of 4 tokens. Two 7-token prompts take 2 blocks each.
        s = make_scheduler(num_gpu_blocks=4, block_size=4, max_num_batched_tokens=32,
                           enable_prefix_caching=False)
        s.add_request(Request("a", list(range(7)), SamplingParams(max_tokens=10)))
        s.add_request(Request("b", list(range(50, 57)), SamplingParams(max_tokens=10)))
        so = s.schedule()
        self.assertEqual(so.num_scheduled_tokens, {"a": 7, "b": 7})
        s.update_from_output(so, fake_runner(so))   # both: 8 tokens, 7 computed
        so = s.schedule()                           # position 7 still fits in block #2
        self.assertEqual(so.num_scheduled_tokens, {"a": 1, "b": 1})
        s.update_from_output(so, fake_runner(so))   # both: 9 tokens, blocks full
        so = s.schedule()                           # a needs a 3rd block -> preempt b (the LAST)
        self.assertEqual(so.preempted_req_ids, {"b"})
        self.assertEqual(so.num_scheduled_tokens, {"a": 1})
        b = s.waiting[0]
        self.assertEqual((b.request_id, b.status, b.num_computed_tokens), ("b", RequestStatus.PREEMPTED, 0))


if __name__ == "__main__":
    unittest.main()
