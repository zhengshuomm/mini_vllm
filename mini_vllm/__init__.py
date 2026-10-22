"""mini_vllm -- a ~1,000-line, CPU-only, pure-PyTorch re-implementation of the
vLLM V1 serving core, written as companion code for the book.

    from mini_vllm import LLMEngine, SamplingParams
    engine = LLMEngine()
    print(engine.generate([[1, 2, 3, 4, 5]], SamplingParams(max_tokens=8)))
"""

from .config import EngineConfig, ModelConfig
from .engine import LLMEngine, RequestOutput
from .sampling_params import SamplingParams

__all__ = ["LLMEngine", "SamplingParams", "ModelConfig", "EngineConfig", "RequestOutput"]
