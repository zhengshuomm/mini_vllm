"""Configuration dataclasses.

vLLM splits configuration into many classes (ModelConfig, CacheConfig,
SchedulerConfig, ParallelConfig, ... all bundled in ``vllm/config.py`` as
``VllmConfig``). mini_vllm keeps only two:

* ``ModelConfig``  -- the shape of the (tiny, randomly initialised) model.
* ``EngineConfig`` -- the knobs of the serving engine: paged KV cache size
  (CacheConfig in vLLM) and scheduler limits (SchedulerConfig in vLLM).
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Shape of TinyLlama, a 2-layer Llama-style decoder (float32, CPU).

    The defaults give a model with only ~90K parameters (90,432) so that every
    lab runs in about a second on a laptop CPU.
    """

    vocab_size: int = 256          # token ids are 0..255
    hidden_size: int = 64          # D: width of the residual stream
    num_layers: int = 2            # number of decoder layers
    num_heads: int = 4             # Hq: query heads
    num_kv_heads: int = 2          # Hkv: key/value heads (GQA: 2 query heads share 1 KV head)
    head_dim: int = 16             # d: hidden_size == num_heads * head_dim
    intermediate_size: int = 128   # width of the SwiGLU MLP
    max_position: int = 1024       # longest sequence RoPE is prepared for (max_model_len)
    rope_theta: float = 10000.0    # RoPE base frequency
    seed: int = 0                  # weights are a deterministic function of this seed


@dataclass
class EngineConfig:
    """Serving-engine knobs (CacheConfig + SchedulerConfig in vLLM)."""

    block_size: int = 4                 # tokens per KV-cache block (vLLM default on GPU: 16)
    num_gpu_blocks: int = 64            # total physical KV blocks in the pool
    max_num_seqs: int = 8               # max requests in the RUNNING list at once
    max_num_batched_tokens: int = 32    # the per-step TOKEN BUDGET shared by everyone
    enable_prefix_caching: bool = True  # reuse full blocks across requests via block hashes
