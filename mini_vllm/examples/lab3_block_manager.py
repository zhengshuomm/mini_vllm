"""Lab 3 -- BlockPool, FreeKVCacheBlockQueue, KVCacheManager and slot_mapping.

Run:  python3 -m mini_vllm.examples.lab3_block_manager

block_size = 4, a pool of 8 blocks. We allocate a 6-token prompt, decode it
to 9 tokens, print the block table and slot mapping, then free it and look at
the eviction order of the free queue.
"""

from mini_vllm.block_pool import BlockPool
from mini_vllm.kv_cache_manager import KVCacheManager
from mini_vllm.request import Request
from mini_vllm.trace import banner, format_block_table, format_free_queue, format_slot_mapping


def slots_for(kv, req, start, end, block_size):
    block_ids = kv.get_block_ids(req.request_id)
    return [block_ids[p // block_size] * block_size + p % block_size for p in range(start, end)]


def main():
    banner("Lab 3: paged KV-cache bookkeeping (block_size=4, 8 blocks)")
    bs = 4
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True)
    kv = KVCacheManager(pool, block_size=bs)

    other = Request("X", [9, 9, 9, 9, 9])          # someone else takes blocks first
    kv.allocate_slots(other, 5)
    print("after X(5 tokens):", format_free_queue(pool))

    req = Request("A", [1, 2, 3, 4, 5, 6])
    new = kv.allocate_slots(req, 6)
    print("A prefill 6 tokens -> new blocks", [b.block_id for b in new])
    print(format_slot_mapping(list(range(6)), slots_for(kv, req, 0, 6, bs), bs))
    req.num_computed_tokens = 6

    for tok in (7, 8, 9):                          # three decode steps
        req.append_output_token_ids(tok)
        pos = req.num_computed_tokens
        new = kv.allocate_slots(req, 1)
        slot = slots_for(kv, req, pos, pos + 1, bs)[0]
        print(f"decode pos {pos}: new blocks {[b.block_id for b in new]}, slot {slot}")
        req.num_computed_tokens += 1

    print("block tables:")
    print(format_block_table(kv, ["X", "A"]))
    print("before free:", format_free_queue(pool))
    kv.free(req)
    print("after  free(A):", format_free_queue(pool), " (* = still cached; A's tail block first)")


if __name__ == "__main__":
    main()
