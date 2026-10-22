"""The engine loop (mirrors ``vllm/v1/engine/core.py::EngineCore.step`` + ``LLMEngine``).

One ``step()`` = one forward pass of the model:

    scheduler_output = scheduler.schedule()                         # who runs, how many tokens
    sampled = model_runner.execute_model(scheduler_output, kv_mgr)  # forward + sample
    finished = scheduler.update_from_output(scheduler_output, sampled)

vLLM runs EngineCore in a separate process and streams results back over
ZeroMQ; mini_vllm calls everything in-process.
"""

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional

from .block_pool import BlockPool
from .config import EngineConfig, ModelConfig
from .kv_cache_manager import KVCacheManager, cdiv
from .model import TinyLlama
from .model_runner import ModelRunner
from .request import Request
from .sampling_params import SamplingParams
from .scheduler import Scheduler, SchedulerOutput


@dataclass
class RequestOutput:
    request_id: str
    prompt_token_ids: List[int]
    output_token_ids: List[int]
    finished: bool


class LLMEngine:
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        engine_config: Optional[EngineConfig] = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.engine_config = engine_config or EngineConfig()
        ec = self.engine_config
        self.model = TinyLlama(self.model_config)
        self.block_pool = BlockPool(ec.num_gpu_blocks, ec.enable_prefix_caching)
        self.kv_cache_manager = KVCacheManager(self.block_pool, ec.block_size, ec.enable_prefix_caching)
        self.scheduler = Scheduler(ec, self.kv_cache_manager)
        self.model_runner = ModelRunner(self.model, self.model_config, ec)
        self.requests: Dict[str, Request] = {}
        self._ids = itertools.count()
        self.num_steps = 0
        self.last_scheduler_output: Optional[SchedulerOutput] = None

    def add_request(
        self,
        prompt_token_ids: List[int],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> str:
        sampling_params = sampling_params or SamplingParams()
        request_id = request_id if request_id is not None else str(next(self._ids))
        if request_id in self.requests:
            raise ValueError(f"duplicate request_id {request_id!r}")
        max_len = len(prompt_token_ids) + sampling_params.max_tokens
        if max_len > self.model_config.max_position:
            raise ValueError(f"prompt + max_tokens = {max_len} exceeds max_position")
        if cdiv(max_len, self.engine_config.block_size) > self.engine_config.num_gpu_blocks:
            raise ValueError("request can never fit in the KV cache (increase num_gpu_blocks)")
        request = Request(request_id, prompt_token_ids, sampling_params)
        self.requests[request_id] = request
        self.scheduler.add_request(request)
        return request_id

    def step(self) -> List[RequestOutput]:
        scheduler_output = self.scheduler.schedule()
        self.last_scheduler_output = scheduler_output
        sampled = self.model_runner.execute_model(scheduler_output, self.kv_cache_manager)
        self.scheduler.update_from_output(scheduler_output, sampled)
        self.num_steps += 1
        outputs = []
        for rid in sampled:
            req = self.requests[rid]
            outputs.append(
                RequestOutput(rid, req.prompt_token_ids, list(req.output_token_ids), req.is_finished())
            )
        return outputs

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def generate(
        self, prompts: List[List[int]], sampling_params: Optional[SamplingParams] = None
    ) -> List[List[int]]:
        """Run all prompts to completion; returns output token ids in prompt order."""
        ids = [self.add_request(p, sampling_params) for p in prompts]
        while self.has_unfinished_requests():
            self.step()
        return [list(self.requests[rid].output_token_ids) for rid in ids]
