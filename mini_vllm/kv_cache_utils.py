"""KV-cache building blocks (mirrors ``vllm/v1/core/kv_cache_utils.py``).

Three things live here:

1. ``hash_block_tokens`` -- the content hash of one FULL block. Each block's
   hash includes its parent's hash, so equal hashes imply equal *prefixes*,
   not just equal 4-token windows. This chain is what makes prefix caching
   safe.
2. ``KVCacheBlock`` -- metadata for one physical block of the KV cache
   (the tensor itself lives in the model runner; this is just bookkeeping).
3. ``FreeKVCacheBlockQueue`` -- a doubly linked list of free blocks giving
   O(1) ``popleft`` / ``append`` / ``remove``. The order is the eviction
   order (LRU at the front). ``remove`` from the MIDDLE in O(1) is needed
   when a prefix-cache hit "revives" a free-but-still-cached block.
"""

import hashlib
import pickle
from typing import List, Optional, Sequence, Tuple

# A block hash is the sha256 digest (32 raw bytes) of the tuple
# (parent_block_hash, tuple(curr_block_token_ids), extra_keys).
# vLLM V1 defines it as ``BlockHash = NewType("BlockHash", bytes)``.
BlockHash = bytes


def hash_block_tokens(
    parent_block_hash: Optional[bytes],
    curr_block_token_ids: Sequence[int],
    extra_keys: Optional[Tuple] = None,
) -> bytes:
    """Hash one full block. ``parent_block_hash`` is None for the first block.

    ``extra_keys`` is where vLLM mixes in things that change the KV values for
    the same tokens: LoRA id, multimodal input hashes, cache salt. mini_vllm
    never needs it but keeps the slot to show where it goes.
    """
    payload = (parent_block_hash, tuple(curr_block_token_ids), extra_keys)
    return hashlib.sha256(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)).digest()


def update_block_hashes(request, block_size: int) -> None:
    """Extend ``request.block_hashes`` with hashes of newly FULL blocks.

    Only full blocks are hashed: a half-filled block's contents can still
    change, so it can never be shared. (vLLM V1 does this incrementally via a
    ``block_hasher`` callback every time tokens are appended to a Request.)
    """
    token_ids = request.all_token_ids
    num_full_blocks = len(token_ids) // block_size
    while len(request.block_hashes) < num_full_blocks:
        i = len(request.block_hashes)
        parent = request.block_hashes[i - 1] if i > 0 else None
        block_tokens = token_ids[i * block_size:(i + 1) * block_size]
        request.block_hashes.append(hash_block_tokens(parent, block_tokens))


class KVCacheBlock:
    """Bookkeeping for one physical KV block (the data is in ModelRunner.kv_caches)."""

    def __init__(self, block_id: int) -> None:
        self.block_id = block_id          # index into the kv_cache tensor's num_blocks dim
        self.ref_cnt = 0                  # how many running requests use this block
        self.block_hash: Optional[bytes] = None  # set once the block is full and cached
        # Intrusive doubly-linked-list pointers, used ONLY by FreeKVCacheBlockQueue.
        self.prev_free_block: Optional["KVCacheBlock"] = None
        self.next_free_block: Optional["KVCacheBlock"] = None

    def reset_hash(self) -> None:
        self.block_hash = None

    def __repr__(self) -> str:
        h = self.block_hash.hex()[:6] if self.block_hash else None
        return f"KVCacheBlock(id={self.block_id}, ref_cnt={self.ref_cnt}, hash={h})"


class FreeKVCacheBlockQueue:
    """Doubly linked list of free blocks; front = next block to (re)use.

    Why not ``collections.deque``? A deque cannot delete an element from the
    middle in O(1). Here the list is *intrusive* (the prev/next pointers live
    inside each KVCacheBlock), so given a block we can unlink it directly.

    Two sentinel nodes (fake head / fake tail) remove all the "is the list
    empty / is this the first node" special cases.

    Eviction order: freed blocks are appended to the TAIL, new blocks are
    taken from the HEAD -> least-recently-freed block is evicted first (LRU).
    """

    def __init__(self, blocks: List[KVCacheBlock]) -> None:
        self.num_free_blocks = len(blocks)
        self.fake_free_list_head = KVCacheBlock(block_id=-1)
        self.fake_free_list_tail = KVCacheBlock(block_id=-1)
        # Link: head <-> blocks[0] <-> ... <-> blocks[-1] <-> tail
        prev = self.fake_free_list_head
        for block in blocks:
            prev.next_free_block = block
            block.prev_free_block = prev
            prev = block
        prev.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = prev

    def popleft(self) -> KVCacheBlock:
        """Take the first (least recently freed) block. O(1)."""
        first = self.fake_free_list_head.next_free_block
        if first is self.fake_free_list_tail:
            raise ValueError("No free blocks available")
        self.remove(first)
        return first

    def remove(self, block: KVCacheBlock) -> None:
        """Unlink ``block`` from wherever it is in the list. O(1)."""
        if block.prev_free_block is None or block.next_free_block is None:
            raise RuntimeError(f"remove() called on a block not in the free list: {block}")
        block.prev_free_block.next_free_block = block.next_free_block
        block.next_free_block.prev_free_block = block.prev_free_block
        block.prev_free_block = block.next_free_block = None
        self.num_free_blocks -= 1

    def append(self, block: KVCacheBlock) -> None:
        """Put ``block`` at the tail (it becomes the LAST candidate for eviction). O(1)."""
        last = self.fake_free_list_tail.prev_free_block
        last.next_free_block = block
        block.prev_free_block = last
        block.next_free_block = self.fake_free_list_tail
        self.fake_free_list_tail.prev_free_block = block
        self.num_free_blocks += 1

    def get_all_free_blocks(self) -> List[KVCacheBlock]:
        """Walk the list front to back (O(n); for tests and traces only)."""
        out = []
        node = self.fake_free_list_head.next_free_block
        while node is not self.fake_free_list_tail:
            out.append(node)
            node = node.next_free_block
        return out
