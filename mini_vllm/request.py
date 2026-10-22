"""The ``Request`` object (mirrors ``vllm/v1/request.py``).

In vLLM V1 a request is a FLAT object: one prompt, one list of output tokens,
one counter ``num_computed_tokens``. There is no SequenceGroup / Sequence
hierarchy any more (that was V0). Parallel sampling (n > 1) is implemented by
fanning out n independent requests that share the prompt prefix through the
prefix cache (see Lab 5).

The single most important field is ``num_computed_tokens``: how many tokens of
``all_token_ids`` already have their K/V written into the paged KV cache.
The scheduler's whole job is to move ``num_computed_tokens`` towards
``num_tokens`` under a per-step token budget.
"""

import enum
from typing import List, Optional, Union

from .sampling_params import SamplingParams


class RequestStatus(enum.Enum):
    WAITING = enum.auto()           # in scheduler.waiting, never scheduled yet
    RUNNING = enum.auto()           # in scheduler.running, owns KV blocks
    PREEMPTED = enum.auto()         # kicked out (blocks freed), back in waiting; will recompute
    FINISHED_STOPPED = enum.auto()  # sampled a stop token
    FINISHED_LENGTH = enum.auto()   # hit max_tokens

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        return status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH)


class Request:
    def __init__(
        self,
        request_id: str,
        prompt_token_ids: List[int],
        sampling_params: Optional[SamplingParams] = None,
    ) -> None:
        self.request_id = request_id
        self.prompt_token_ids: List[int] = list(prompt_token_ids)
        self.output_token_ids: List[int] = []
        self.sampling_params = sampling_params or SamplingParams()
        self.status = RequestStatus.WAITING
        # How many tokens (prompt + output) already have K/V in the cache.
        self.num_computed_tokens = 0
        # Hash of every FULL block of all_token_ids, in order (prefix caching).
        # Filled lazily by kv_cache_utils.update_block_hashes().
        self.block_hashes: List[bytes] = []
        # How many times this request has been preempted (for traces).
        self.num_preemptions = 0

    # ---------------------------------------------------------------- views
    @property
    def all_token_ids(self) -> List[int]:
        """prompt + generated tokens: the full sequence the model sees."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    # -------------------------------------------------------------- updates
    def append_output_token_ids(self, tok: Union[int, List[int]]) -> None:
        """Append one sampled token (or a list, e.g. accepted spec tokens)."""
        if isinstance(tok, int):
            self.output_token_ids.append(tok)
        else:
            self.output_token_ids.extend(int(t) for t in tok)

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def __repr__(self) -> str:
        return (
            f"Request({self.request_id!r}, status={self.status.name}, "
            f"num_tokens={self.num_tokens}, num_computed_tokens={self.num_computed_tokens})"
        )
