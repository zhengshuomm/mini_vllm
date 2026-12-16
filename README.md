# mini_vllm

Companion code for [**Understanding & Building vLLM From Scratch**](https://leanpub.com/vllm-from-scratch) / **《从零手搓与吃透 vLLM》** by Alan Haverford (426 pp · full-color diagrams, hand derivations & runnable PyTorch labs).

> **Book & Free Sample:** Download the free 26-page sample PDF or get the full 426-page ebook on Leanpub: [**Understanding & Building vLLM From Scratch**](https://leanpub.com/vllm-from-scratch).
> Want the complete stack (Inference + RL Post-Training + 5D Distributed Training, 1,136 pages total)? See the [**LLM Systems From Scratch: Complete 3-Book Trilogy Bundle**](https://leanpub.com/b/llm-systems-from-scratch) (save 25%–33% vs. buying individually).

```bash
git clone https://github.com/zhengshuomm/mini_vllm.git && cd mini_vllm
pip install torch==2.8.0                                  # the CPU wheel is enough
python -m unittest discover -s mini_vllm/tests -t .       # 24 tests
python -m mini_vllm.examples.lab1_kv_cache                # ... through lab8_full_engine
```

Verified with Python 3.9 and PyTorch 2.8.0 on CPU. Licensed under the Apache License 2.0 (see `LICENSE` and `NOTICE`).

---


`mini_vllm` is a ~1,000-line, CPU-only, pure-PyTorch re-implementation of the **vLLM V1** serving
core. Every class and method uses the same name as in vLLM so that you can open the real source
side by side (`vllm/v1/...`). The only dependency is `torch` (tested with torch 2.8, Python 3.9+).

```
python -m unittest discover -s mini_vllm/tests -t .     # run from the repository root
python -m mini_vllm.examples.lab8_full_engine           # any lab: lab1_kv_cache ... lab8_full_engine
```
(Use `python3` if your system has no `python` command.)

```python
from mini_vllm import LLMEngine, SamplingParams, EngineConfig
engine = LLMEngine(engine_config=EngineConfig(num_gpu_blocks=16, max_num_batched_tokens=12))
print(engine.generate([[1, 2, 3, 4, 5], [1, 2, 3, 9]], SamplingParams(max_tokens=8)))
```

## What it implements

* **TinyLlama** — 2-layer Llama (RMSNorm, RoPE, GQA, SwiGLU, tied lm_head), deterministic random
  weights. Two forward paths: `forward_reference` (plain causal attention, the ground truth) and
  `forward` (paged KV cache + flat varlen batch, the vLLM way).
* **V1 scheduler** — one token budget (`max_num_batched_tokens`) shared by decodes and chunked
  prefills; RUNNING first, then WAITING from the front; recompute preemption of the last running
  request; only `waiting` + `running` (no swapped queue).
* **Paged KV cache** — `KVCacheBlock`, O(1) `FreeKVCacheBlockQueue`, `BlockPool`, `KVCacheManager`,
  block tables and `slot_mapping`, KV layout `[2, num_blocks, block_size, num_kv_heads, head_dim]`.
* **Prefix caching** — chained block hashes, free-but-cached blocks revived by `touch`, LRU eviction
  on reuse, never caching the whole prompt.
* **Attention** — `reshape_and_cache` + `paged_attention` with FlashAttention-style metadata
  (`query_start_loc`, `seq_lens`, `block_table`, `slot_mapping`).
* **Speculative decoding** — n-gram proposer + greedy/stochastic rejection sampling.

The headline test (`tests/test_engine.py`) checks that the paged engine's greedy output equals plain
`forward_reference` greedy decoding for 8 concurrent prompts with shared prefixes, chunked prefill
and forced preemption.

## File map (mini_vllm → vLLM V1)

| mini_vllm | vLLM | Lab |
|---|---|---|
| `config.py` (`ModelConfig`, `EngineConfig`) | `vllm/config.py` (`VllmConfig`: ModelConfig, CacheConfig, SchedulerConfig) | 1 |
| `model.py` (`TinyLlama`) | `vllm/model_executor/models/llama.py` | 1, 4 |
| `sampling_params.py` | `vllm/sampling_params.py` | 2 |
| `request.py` (`Request`, `RequestStatus`) | `vllm/v1/request.py` | 2 |
| `scheduler.py` (`Scheduler`, `SchedulerOutput`) | `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/output.py`, `utils.py` (`check_stop`) | 2, 8 |
| `kv_cache_utils.py` (`KVCacheBlock`, `FreeKVCacheBlockQueue`, `hash_block_tokens`) | `vllm/v1/core/kv_cache_utils.py` | 3, 5 |
| `block_pool.py` (`BlockPool`) | `vllm/v1/core/block_pool.py` | 3, 5 |
| `kv_cache_manager.py` (`KVCacheManager`) | `vllm/v1/core/kv_cache_manager.py` | 3, 5 |
| `attention.py` (`AttentionMetadata`, `reshape_and_cache`, `paged_attention`) | `vllm/v1/attention/backends/flash_attn.py`, `csrc/cache_kernels.cu` | 4 |
| `model_runner.py` (`ModelRunner`) | `vllm/v1/worker/gpu_model_runner.py` | 6 |
| `sampler.py` (`sample`) | `vllm/v1/sample/sampler.py` | 6 |
| `spec_decode.py` (`NgramProposer`, `rejection_sample`) | `vllm/v1/spec_decode/ngram_proposer.py`, `vllm/v1/sample/rejection_sampler.py` | 7 |
| `engine.py` (`LLMEngine`, `RequestOutput`) | `vllm/v1/engine/llm_engine.py`, `vllm/v1/engine/core.py` (`EngineCore.step`) | 8 |
| `trace.py` | — (pretty printers for the book) | all |

## Labs

| Lab | Command | Shows |
|---|---|---|
| 1 | `python -m mini_vllm.examples.lab1_kv_cache` | reference forward; naive O(T²) generation vs. KV cache (same tokens) |
| 2 | `python -m mini_vllm.examples.lab2_scheduler` | `Request` + `Scheduler` token budget with a fake runner, chunked prompt |
| 3 | `python -m mini_vllm.examples.lab3_block_manager` | `BlockPool` / free queue / `KVCacheManager`, slot_mapping trace (block_size=4) |
| 4 | `python -m mini_vllm.examples.lab4_paged_attention` | `reshape_and_cache` + `paged_attention` == dense attention |
| 5 | `python -m mini_vllm.examples.lab5_prefix_caching` | prefix-cache hit rates; parallel sampling as n requests sharing blocks |
| 6 | `python -m mini_vllm.examples.lab6_chunked_prefill` | mixed decode + prefill-chunk batch metadata |
| 7 | `python -m mini_vllm.examples.lab7_spec_decode` | n-gram speculative decoding == greedy; rejection sampling keeps p |
| 8 | `python -m mini_vllm.examples.lab8_full_engine` | full engine with prefix cache, chunking, preemption, verified vs. reference |

## Deliberate simplifications (vs. real vLLM)

* CPU, float32, one process; no CUDA graphs, no tensor parallelism, no async scheduling.
* The model runner rebuilds its inputs from the `Request` objects every step (vLLM keeps a
  persistent `InputBatch` and applies diffs).
* `num_computed_tokens` is advanced in `Scheduler.update_from_output` (early V1); newer vLLM does it
  at the end of `schedule()`.
* One block per hash in `cached_block_hash_to_block` (vLLM tolerates duplicates); no reserved null
  block; speculative decoding is demonstrated standalone (Lab 7), not wired into the scheduler.

---

## The *LLM Systems From Scratch* Trilogy

All three books follow the same first-principles engineering style: architecture diagrams, hand-worked byte/memory calculations, and source-level walkthroughs.

| Book | Scope | Length & Formats | Links |
|---|---|---|---|
| **1. Understanding & Building vLLM From Scratch** | KV cache roofline math, continuous batching, vLLM V1 scheduler, PagedAttention blocks & Triton/CUDA kernels, prefix caching, chunked prefill, disaggregated serving, speculative & guided decoding, CUDA Graphs, quantization, hybrid KV cache | 426 pp · PDF + `mini_vllm` code | [Leanpub (Free 26p Sample)](https://leanpub.com/vllm-from-scratch) · [Code](https://github.com/zhengshuomm/mini_vllm) |
| **2. verl From Scratch** | PPO, GAE, GRPO, Dr. GRPO, RLOO, DAPO & KL estimators, HybridFlow DataProto & Ray workers, verl v0.9.1 source walkthrough, vLLM/SGLang hybrid rollouts, FSDP2/Megatron, multi-turn AgentLoop & RL diagnostics | 331 pp · PDF + EPUB + `mini_verl` code | [Leanpub (Free Sample)](https://leanpub.com/verl-from-scratch) · [Code](https://github.com/zhengshuomm/min_verl) |
| **3. Mastering LLM Model Parallelism From Scratch** | 16P AdamW & activation memory anatomy, 6 NCCL collectives, ZeRO-1/2/3 & PyTorch FSDP2, Megatron TP/SP, Context Parallelism & Ring Attention, GPipe/1F1B/Zero-Bubble/DualPipe, MoE EP, Llama-3 405B & DeepSeek-V3 671B case studies | 379 pp · PDF | [Leanpub (Free 26p Sample)](https://leanpub.com/llm-model-parallelism-from-scratch) |
| **Complete 3-Book Trilogy Bundle** | All 3 books (1,136 pages) + `mini_vllm` & `mini_verl` companion code — **25%–33% off** | 1,136 pp · PDF + EPUB + Code | [**Get the Trilogy Bundle on Leanpub**](https://leanpub.com/b/llm-systems-from-scratch) |

Looking for foundational GPU/CUDA & distributed-systems textbooks to pair with this repo (PMPP 4th Ed, DDIA, Systems Performance, AI Engineering)? See the [**2026 LLM Systems & GPU Engineering Reading List**](https://testprep-toolkit.vercel.app/llm-systems-reading-list.html).

*Independent engineering works by Alan Haverford; not affiliated with or endorsed by the vLLM project, the verl project, ByteDance Seed, NVIDIA, Meta, DeepSeek, or PyTorch.*
