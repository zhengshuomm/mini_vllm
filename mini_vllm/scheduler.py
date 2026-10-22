"""The V1 scheduler (mirrors ``vllm/v1/core/sched/scheduler.py``).

The whole algorithm in one paragraph
------------------------------------
There is ONE token budget per step (``max_num_batched_tokens``). There is no
separate "prefill phase" and "decode phase": every request simply wants
``num_tokens - num_computed_tokens`` more tokens computed. A decoding request
wants 1, a fresh prompt wants all of its prompt, a half-done prompt wants the
rest. The scheduler hands out the budget:

1. RUNNING requests first, in order. Each gets
   ``min(still_needed, token_budget)`` tokens -- a long prompt that does not
   fit gets a CHUNK (chunked prefill). If ``allocate_slots`` fails because
   the pool is out of blocks, the LAST running request is preempted
   (blocks freed, ``num_computed_tokens = 0``, pushed back to the FRONT of
   ``waiting``) and we retry. vLLM V1 only does *recompute* preemption --
   there is no swapped queue and no CPU swap space.
2. Then WAITING requests from the front, while budget, ``max_num_seqs`` and
   free blocks allow. A prefix-cache lookup first skips already-cached blocks.

The output is just ``{request_id: num_scheduled_tokens}`` plus bookkeeping.
"""

import collections
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Set

from .config import EngineConfig
from .kv_cache_manager import KVCacheManager
from .request import Request, RequestStatus


@dataclass
class SchedulerOutput:
    # Requests scheduled for the first time (worker has never seen them).
    scheduled_new_reqs: List[Request] = field(default_factory=list)
    # Requests the worker already knows: continuing running requests and
    # requests resumed after preemption.
    scheduled_cached_reqs: List[Request] = field(default_factory=list)
    # request_id -> number of tokens to compute this step. THE key output.
    num_scheduled_tokens: Dict[str, int] = field(default_factory=dict)
    total_num_scheduled_tokens: int = 0
    preempted_req_ids: Set[str] = field(default_factory=set)
    # Requests that finished since the previous step (worker can drop their state).
    finished_req_ids: Set[str] = field(default_factory=set)


class Scheduler:
    def __init__(self, engine_config: EngineConfig, kv_cache_manager: KVCacheManager) -> None:
        self.engine_config = engine_config
        self.kv_cache_manager = kv_cache_manager
        self.max_num_seqs = engine_config.max_num_seqs
        self.max_num_batched_tokens = engine_config.max_num_batched_tokens
        self.waiting: Deque[Request] = collections.deque()
        self.running: List[Request] = []
        self.finished_req_ids: Set[str] = set()
        self.num_preemptions = 0  # total, for traces/tests

    def add_request(self, request: Request) -> None:
        self.waiting.append(request)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------ schedule
    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        token_budget = self.max_num_batched_tokens

        # ---- 1) RUNNING requests (decodes and unfinished prompt chunks) ----
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            num_new_tokens = request.num_tokens - request.num_computed_tokens
            num_new_tokens = min(num_new_tokens, token_budget)
            assert num_new_tokens > 0

            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens)
                if new_blocks is not None:
                    can_schedule = True
                    break
                # Out of blocks: preempt the LOWEST-priority request = the last one.
                preempted_req = self.running.pop()
                self._preempt(preempted_req)
                out.preempted_req_ids.add(preempted_req.request_id)
                if preempted_req is request:  # we just evicted ourselves
                    can_schedule = False
                    break
            if not can_schedule:
                break

            out.scheduled_cached_reqs.append(request)
            out.num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

        # ---- 2) WAITING requests (new or preempted), only if nobody was preempted ----
        if not out.preempted_req_ids:
            while self.waiting and token_budget > 0:
                if len(self.running) == self.max_num_seqs:
                    break
                request = self.waiting[0]

                # Prefix cache: which leading blocks are already computed?
                computed_blocks, num_computed_tokens = self.kv_cache_manager.get_computed_blocks(request)
                num_new_tokens = request.num_tokens - num_computed_tokens
                num_new_tokens = min(num_new_tokens, token_budget)
                assert num_new_tokens > 0

                new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens, computed_blocks)
                if new_blocks is None:
                    break  # not enough memory; try again next step (FCFS: don't skip ahead)

                self.waiting.popleft()
                self.running.append(request)
                if request.status == RequestStatus.WAITING:
                    out.scheduled_new_reqs.append(request)
                else:  # RequestStatus.PREEMPTED -> resumed
                    out.scheduled_cached_reqs.append(request)
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens  # skip the cached prefix
                out.num_scheduled_tokens[request.request_id] = num_new_tokens
                token_budget -= num_new_tokens

        out.total_num_scheduled_tokens = sum(out.num_scheduled_tokens.values())
        assert out.total_num_scheduled_tokens <= self.max_num_batched_tokens
        out.finished_req_ids = self.finished_req_ids
        self.finished_req_ids = set()
        return out

    def _preempt(self, request: Request) -> None:
        """Recompute-style preemption: drop all KV, start over later."""
        self.kv_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(request)  # front of the line: resume first

    # ------------------------------------------------------ after the step
    def update_from_output(
        self, scheduler_output: SchedulerOutput, sampled_token_ids: Dict[str, int]
    ) -> List[Request]:
        """Advance counters, append sampled tokens, detect finished requests.

        ``sampled_token_ids`` only contains requests whose scheduled chunk
        reached the end of their sequence (a partial prompt chunk samples
        nothing). Returns the requests that finished in this step.

        (Early V1 advanced ``num_computed_tokens`` here; newer vLLM does it at
        the end of ``schedule()`` so that scheduling can overlap execution.)
        """
        newly_finished: List[Request] = []
        for request in self.running:
            num_tokens = scheduler_output.num_scheduled_tokens.get(request.request_id, 0)
            if num_tokens == 0:
                continue
            request.num_computed_tokens += num_tokens
            token_id = sampled_token_ids.get(request.request_id)
            if token_id is None:
                continue  # partial prefill chunk: nothing sampled yet
            request.append_output_token_ids(token_id)
            if self._check_stop(request):
                newly_finished.append(request)

        for request in newly_finished:
            self.running.remove(request)
            self.kv_cache_manager.free(request)
            self.finished_req_ids.add(request.request_id)
        return newly_finished

    @staticmethod
    def _check_stop(request: Request) -> bool:
        """Mirrors ``vllm/v1/core/sched/utils.py::check_stop``."""
        params = request.sampling_params
        if request.num_output_tokens >= params.max_tokens:
            request.status = RequestStatus.FINISHED_LENGTH
            return True
        if request.output_token_ids[-1] in params.stop_token_ids:
            request.status = RequestStatus.FINISHED_STOPPED
            return True
        return False
