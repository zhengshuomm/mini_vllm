"""Per-request sampling options (mirrors ``vllm/sampling_params.py``)."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SamplingParams:
    """How to turn logits into the next token, and when to stop.

    * ``temperature == 0.0`` means greedy decoding (always pick argmax).
    * ``stop_token_ids``: generation stops right after one of these is sampled
      (the stop token itself is kept in the output, like vLLM's EOS handling).
    * ``max_tokens``: hard cap on the number of generated tokens.
    * ``seed``: makes random sampling reproducible per request.
    """

    max_tokens: int = 16
    temperature: float = 0.0
    stop_token_ids: Tuple[int, ...] = ()
    seed: Optional[int] = None

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0
