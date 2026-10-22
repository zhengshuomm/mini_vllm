"""Per-request block tables (mirrors ``vllm/v1/core/kv_cache_manager.py``).

``KVCacheManager`` is the scheduler's only window into KV memory:

* ``get_computed_blocks(request)``  -- prefix-cache lookup before first scheduling
* ``allocate_slots(request, n)``    -- make room for n more tokens (or say "no")
* ``free(request)``                 -- give all blocks back

It keeps ``req_to_blocks[request_id]``: the request's **block table**, i.e. the
list of physical blocks holding logical blocks 0, 1, 2, ... of the sequence.
Token at position p lives in block ``req_to_blocks[rid][p // block_size]`` at
offset ``p % block_size``.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .block_pool import BlockPool
from .kv_cache_utils import KVCacheBlock, update_block_hashes


def cdiv(a: int, b: int) -> int:
    """Ceiling division: number of blocks needed for ``a`` tokens."""
    return -(-a // b)


class KVCacheManager:
    def __init__(self, block_pool: BlockPool, block_size: int, enable_caching: bool = True) -> None:
        self.block_pool = block_pool
        self.block_size = block_size
        self.enable_caching = enable_caching
        # request_id -> block table (list of physical blocks, logical order)
        self.req_to_blocks: Dict[str, List[KVCacheBlock]] = defaultdict(list)
        # request_id -> how many leading blocks are already registered in the cache
        self.num_cached_block: Dict[str, int] = {}
        # Prefix-cache statistics (vLLM: PrefixCacheStats).
        self.num_queried_tokens = 0
        self.num_hit_tokens = 0

    # -------------------------------------------------------- prefix cache
    def get_computed_blocks(self, request) -> Tuple[List[KVCacheBlock], int]:
        """Longest run of leading blocks whose K/V is already cached.

        Returns (blocks, num_computed_tokens). The match walks the hash chain
        block by block and stops at the first miss. It NEVER covers the whole
        sequence: the last token must be recomputed so the model produces
        logits to sample the next token from.
        """
        if not self.enable_caching:
            return [], 0
        update_block_hashes(request, self.block_size)
        max_cache_hit_length = request.num_tokens - 1
        max_num_blocks = max_cache_hit_length // self.block_size
        computed_blocks: List[KVCacheBlock] = []
        for block_hash in request.block_hashes[:max_num_blocks]:
            block = self.block_pool.get_cached_block(block_hash)
            if block is None:
                break
            computed_blocks.append(block)
        num_computed_tokens = len(computed_blocks) * self.block_size
        self.num_queried_tokens += request.num_tokens
        self.num_hit_tokens += num_computed_tokens
        return computed_blocks, num_computed_tokens

    # ------------------------------------------------------------ allocate
    def allocate_slots(
        self,
        request,
        num_new_tokens: int,
        new_computed_blocks: Optional[List[KVCacheBlock]] = None,
    ) -> Optional[List[KVCacheBlock]]:
        """Ensure the block table can hold ``num_new_tokens`` more tokens.

        Returns the list of newly allocated blocks (possibly empty), or None
        if the pool does not have enough free blocks -- the scheduler then
        preempts someone (running request) or stops admitting (waiting request).
        """
        new_computed_blocks = new_computed_blocks or []
        req_blocks = self.req_to_blocks[request.request_id]

        # Tokens whose K/V will be in the cache after this step.
        num_computed_tokens = request.num_computed_tokens + len(new_computed_blocks) * self.block_size
        num_required_blocks = cdiv(num_computed_tokens + num_new_tokens, self.block_size)
        num_new_blocks = num_required_blocks - len(req_blocks) - len(new_computed_blocks)

        # Prefix-hit blocks that are currently free (ref_cnt == 0) will be
        # pulled out of the free queue by touch(), so they also cost capacity.
        num_evictable_computed_blocks = sum(1 for b in new_computed_blocks if b.ref_cnt == 0)
        if num_new_blocks > self.block_pool.get_num_free_blocks() - num_evictable_computed_blocks:
            return None  # cannot fit: caller must preempt or wait

        # 1) Share the prefix-hit blocks.
        if self.enable_caching:
            self.block_pool.touch(new_computed_blocks)
        req_blocks.extend(new_computed_blocks)

        # 2) Grab fresh blocks for the rest.
        new_blocks = self.block_pool.get_new_blocks(num_new_blocks) if num_new_blocks > 0 else []
        req_blocks.extend(new_blocks)

        # 3) Register blocks that will be FULL after this step in the prefix cache.
        #    (Their K/V is written by the model runner later in this same step.)
        if self.enable_caching:
            num_tokens_to_cache = min(num_computed_tokens + num_new_tokens, request.num_tokens)
            num_full_blocks = num_tokens_to_cache // self.block_size
            update_block_hashes(request, self.block_size)
            num_cached = self.num_cached_block.get(request.request_id, 0)
            self.block_pool.cache_full_blocks(request, req_blocks, num_cached, num_full_blocks, self.block_size)
            self.num_cached_block[request.request_id] = max(num_cached, num_full_blocks)
        return new_blocks

    # ---------------------------------------------------------------- free
    def free(self, request) -> None:
        """Release every block of ``request`` (finished or preempted).

        Blocks are freed in REVERSE order: the tail of a sequence is the part
        least likely to be shared, so it should be the first to be evicted.
        """
        blocks = self.req_to_blocks.pop(request.request_id, [])
        self.block_pool.free_blocks(reversed(blocks))
        self.num_cached_block.pop(request.request_id, None)

    def get_block_ids(self, request_id: str) -> List[int]:
        return [b.block_id for b in self.req_to_blocks.get(request_id, [])]

    @property
    def prefix_cache_hit_rate(self) -> float:
        return self.num_hit_tokens / self.num_queried_tokens if self.num_queried_tokens else 0.0
