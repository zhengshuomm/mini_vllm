"""The pool of physical KV blocks (mirrors ``vllm/v1/core/block_pool.py``).

``BlockPool`` owns every ``KVCacheBlock`` and answers three questions:

* "Give me N fresh blocks"          -> ``get_new_blocks``  (may evict cached ones)
* "Is a block with this hash cached?" -> ``get_cached_block``
* "These blocks are full, remember their hashes" -> ``cache_full_blocks``

A block can be in one of three states:

    in use        ref_cnt > 0                       (not in the free queue)
    free+cached   ref_cnt == 0, block_hash set      (in the free queue, still hit-able!)
    free+empty    ref_cnt == 0, block_hash None     (in the free queue)

"free+cached" is the trick behind vLLM's prefix cache: freeing a block does
NOT erase its contents. Until the block is popped for reuse, a later request
with the same prefix can revive it with ``touch``.
"""

from typing import Dict, List, Optional

from .kv_cache_utils import BlockHash, FreeKVCacheBlockQueue, KVCacheBlock


class BlockPool:
    def __init__(self, num_gpu_blocks: int, enable_caching: bool = True) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.blocks: List[KVCacheBlock] = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        # All blocks start free, in block_id order.
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
        # hash -> block, for every block whose (full) content is cached.
        # (vLLM maps hash -> {block_id: block} to tolerate duplicates; we keep
        #  the first block registered for a hash, which is enough to be correct.)
        self.cached_block_hash_to_block: Dict[BlockHash, KVCacheBlock] = {}
        # NOTE: real vLLM also reserves block 0 as a "null block" placeholder
        # (used e.g. by sliding-window attention). mini_vllm does not need it.

    # ------------------------------------------------------------ allocation
    def get_new_blocks(self, num_blocks: int) -> List[KVCacheBlock]:
        """Pop ``num_blocks`` blocks from the FRONT of the free queue.

        If a popped block still carries a cached hash, that cache entry is
        evicted now: the block is about to be overwritten with new K/V.
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        ret = []
        for _ in range(num_blocks):
            block = self.free_block_queue.popleft()
            if self.enable_caching:
                self._maybe_evict_cached_block(block)
            assert block.ref_cnt == 0
            block.ref_cnt += 1
            ret.append(block)
        return ret

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """Forget ``block``'s hash (prefix-cache eviction). Returns True if evicted."""
        if block.block_hash is None:
            return False
        if self.cached_block_hash_to_block.get(block.block_hash) is block:
            del self.cached_block_hash_to_block[block.block_hash]
        block.reset_hash()
        return True

    # --------------------------------------------------------- prefix cache
    def get_cached_block(self, block_hash: BlockHash) -> Optional[KVCacheBlock]:
        return self.cached_block_hash_to_block.get(block_hash)

    def cache_full_blocks(
        self,
        request,
        blocks: List[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
    ) -> None:
        """Register blocks[num_cached_blocks:num_full_blocks] in the cache.

        ``request.block_hashes[i]`` must already hold the hash of block i.
        """
        if num_cached_blocks >= num_full_blocks:
            return
        assert len(request.block_hashes) >= num_full_blocks
        for i in range(num_cached_blocks, num_full_blocks):
            block = blocks[i]
            if block.block_hash is not None:  # e.g. a block that came from a cache hit
                continue
            block_hash = request.block_hashes[i]
            block.block_hash = block_hash
            self.cached_block_hash_to_block.setdefault(block_hash, block)

    # ------------------------------------------------------ ref counting
    def touch(self, blocks: List[KVCacheBlock]) -> None:
        """A request starts sharing ``blocks`` (prefix-cache hit).

        A block with ref_cnt == 0 is sitting in the free queue (free+cached):
        pull it out so nobody evicts it while we use it.
        """
        for block in blocks:
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)  # O(1) removal from the MIDDLE
            block.ref_cnt += 1

    def free_blocks(self, ordered_blocks) -> None:
        """Drop one reference from each block; blocks reaching 0 go to the TAIL.

        The caller decides the order. KVCacheManager.free passes blocks in
        REVERSE so a request's tail blocks (least likely to be shared) are
        appended first and therefore evicted first.
        """
        for block in ordered_blocks:
            block.ref_cnt -= 1
            assert block.ref_cnt >= 0
            if block.ref_cnt == 0:
                self.free_block_queue.append(block)

    def get_num_free_blocks(self) -> int:
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        return 1.0 - self.get_num_free_blocks() / self.num_gpu_blocks
