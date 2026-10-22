"""Turn a SchedulerOutput into tensors and run the model
(mirrors ``vllm/v1/worker/gpu_model_runner.py``: ``_prepare_inputs`` + ``execute_model``).

The model runner owns the actual KV-cache tensors. Each step it:

1. flattens every scheduled request's NEW tokens into one 1-D batch
   (``input_ids``, ``positions``) -- no padding, prefill chunks and decodes mixed;
2. builds the FlashAttention-style ``AttentionMetadata``
   (``query_start_loc``, ``seq_lens``, ``block_table``, ``slot_mapping``);
3. runs ``TinyLlama.forward`` and computes logits only at the LAST new token of
   each request (``logits_indices``);
4. samples, and keeps the token only for requests whose chunk reached the end of
   the sequence (a partial prompt chunk has no "next token" yet).

Simplification: vLLM keeps a *persistent batch* (``InputBatch``) on the GPU and
only applies diffs each step; mini_vllm rebuilds everything from the Request
objects every step, which is slower but easier to read.
"""

from typing import Dict, List, Optional, Tuple

import torch

from .attention import AttentionMetadata
from .config import EngineConfig, ModelConfig
from .kv_cache_manager import KVCacheManager
from .model import TinyLlama
from .request import Request
from .sampler import sample
from .scheduler import SchedulerOutput


class ModelRunner:
    def __init__(self, model: TinyLlama, model_config: ModelConfig, engine_config: EngineConfig) -> None:
        self.model = model
        self.model_config = model_config
        self.engine_config = engine_config
        self.block_size = engine_config.block_size
        # One paged KV tensor per layer: [2, num_blocks, block_size, Hkv, d].
        self.kv_caches: List[torch.Tensor] = [
            torch.zeros(
                2,
                engine_config.num_gpu_blocks,
                engine_config.block_size,
                model_config.num_kv_heads,
                model_config.head_dim,
            )
            for _ in range(model_config.num_layers)
        ]
        self.generators: Dict[str, Optional[torch.Generator]] = {}

    @staticmethod
    def scheduled_requests(scheduler_output: SchedulerOutput) -> List[Request]:
        """Batch order used for every tensor: new requests, then cached ones."""
        return scheduler_output.scheduled_new_reqs + scheduler_output.scheduled_cached_reqs

    def prepare_inputs(
        self, scheduler_output: SchedulerOutput, kv_cache_manager: KVCacheManager
    ) -> Tuple[torch.Tensor, torch.Tensor, AttentionMetadata, torch.Tensor]:
        bs = self.block_size
        input_ids, positions, slot_mapping = [], [], []
        query_start_loc, seq_lens, block_tables = [0], [], []

        for req in self.scheduled_requests(scheduler_output):
            n = scheduler_output.num_scheduled_tokens[req.request_id]
            start = req.num_computed_tokens          # first position NOT yet in the cache
            block_ids = kv_cache_manager.get_block_ids(req.request_id)
            for pos in range(start, start + n):
                input_ids.append(req.all_token_ids[pos])
                positions.append(pos)
                # slot = physical block of this position * block_size + offset in block
                slot_mapping.append(block_ids[pos // bs] * bs + pos % bs)
            query_start_loc.append(query_start_loc[-1] + n)
            seq_lens.append(start + n)               # context length after this step
            block_tables.append(block_ids)

        max_blocks = max(len(b) for b in block_tables)
        block_table = torch.zeros(len(block_tables), max_blocks, dtype=torch.long)
        for i, ids in enumerate(block_tables):
            block_table[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

        attn_metadata = AttentionMetadata(
            query_start_loc=torch.tensor(query_start_loc, dtype=torch.long),
            seq_lens=torch.tensor(seq_lens, dtype=torch.long),
            block_table=block_table,
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long),
        )
        # Last new token of every request = where its next-token logits come from.
        logits_indices = attn_metadata.query_start_loc[1:] - 1
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(positions, dtype=torch.long),
            attn_metadata,
            logits_indices,
        )

    @torch.no_grad()
    def execute_model(
        self, scheduler_output: SchedulerOutput, kv_cache_manager: KVCacheManager
    ) -> Dict[str, int]:
        for rid in scheduler_output.finished_req_ids:
            self.generators.pop(rid, None)
        reqs = self.scheduled_requests(scheduler_output)
        if not reqs:
            return {}

        input_ids, positions, attn_metadata, logits_indices = self.prepare_inputs(
            scheduler_output, kv_cache_manager
        )
        hidden = self.model.forward(input_ids, positions, self.kv_caches, attn_metadata)
        logits = self.model.compute_logits(hidden[logits_indices])  # [B, V]

        # Only requests whose chunk reaches the end of the sequence get a token.
        # (vLLM samples every row and discards partial-prefill rows; we skip them
        #  so a seeded generator is not advanced by a throw-away sample.)
        keep = [
            i for i, r in enumerate(reqs)
            if r.num_computed_tokens + scheduler_output.num_scheduled_tokens[r.request_id] == r.num_tokens
        ]
        if not keep:
            return {}
        params = [reqs[i].sampling_params for i in keep]
        gens = [self._generator(reqs[i]) for i in keep]
        sampled = sample(logits[keep], params, gens)
        return {reqs[i].request_id: int(tok) for i, tok in zip(keep, sampled)}

    def _generator(self, req: Request) -> Optional[torch.Generator]:
        if req.request_id not in self.generators:
            seed = req.sampling_params.seed
            self.generators[req.request_id] = (
                torch.Generator().manual_seed(seed) if seed is not None else None
            )
        return self.generators[req.request_id]
