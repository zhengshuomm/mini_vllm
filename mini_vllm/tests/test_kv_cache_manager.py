import unittest

from mini_vllm.block_pool import BlockPool
from mini_vllm.kv_cache_manager import KVCacheManager
from mini_vllm.kv_cache_utils import update_block_hashes
from mini_vllm.request import Request


class TestBlockPool(unittest.TestCase):
    def test_eviction_of_cached_free_block(self):
        pool = BlockPool(num_gpu_blocks=2, enable_caching=True)
        req = Request("a", [1, 2, 3, 4, 5, 6, 7, 8])
        update_block_hashes(req, 4)
        blocks = pool.get_new_blocks(2)
        pool.cache_full_blocks(req, blocks, 0, 2, 4)
        self.assertIs(pool.get_cached_block(req.block_hashes[0]), blocks[0])
        pool.free_blocks(reversed(blocks))      # free+cached, tail block first in queue
        self.assertEqual(pool.get_num_free_blocks(), 2)
        self.assertIs(pool.get_cached_block(req.block_hashes[1]), blocks[1])
        # Reusing one block evicts the LRU one = block[1] (freed first).
        new = pool.get_new_blocks(1)
        self.assertIs(new[0], blocks[1])
        self.assertIsNone(pool.get_cached_block(req.block_hashes[1]))
        self.assertIsNone(new[0].block_hash)
        self.assertIs(pool.get_cached_block(req.block_hashes[0]), blocks[0])

    def test_touch_revives_free_cached_block(self):
        pool = BlockPool(num_gpu_blocks=3)
        b = pool.get_new_blocks(1)[0]
        pool.free_blocks([b])
        self.assertEqual(pool.get_num_free_blocks(), 3)
        pool.touch([b])
        self.assertEqual(b.ref_cnt, 1)
        self.assertEqual(pool.get_num_free_blocks(), 2)
        self.assertNotIn(b, pool.free_block_queue.get_all_free_blocks())

    def test_not_enough_blocks(self):
        pool = BlockPool(num_gpu_blocks=2)
        with self.assertRaises(ValueError):
            pool.get_new_blocks(3)


class TestKVCacheManager(unittest.TestCase):
    def setUp(self):
        self.pool = BlockPool(num_gpu_blocks=8)
        self.mgr = KVCacheManager(self.pool, block_size=4)

    def test_allocate_and_free(self):
        req = Request("a", list(range(10)))
        new = self.mgr.allocate_slots(req, 10)
        self.assertEqual(len(new), 3)                    # ceil(10 / 4)
        self.assertEqual(self.mgr.get_block_ids("a"), [0, 1, 2])
        self.assertEqual(self.pool.get_num_free_blocks(), 5)
        # Decode: 10 -> 12 tokens fits in block 2, no new block.
        req.num_computed_tokens = 10
        req.append_output_token_ids(99)
        req.append_output_token_ids(98)
        self.assertEqual(self.mgr.allocate_slots(req, 2), [])
        # 13th token needs block 3.
        req.num_computed_tokens = 12
        req.append_output_token_ids(97)
        self.assertEqual(len(self.mgr.allocate_slots(req, 1)), 1)
        self.mgr.free(req)
        self.assertEqual(self.pool.get_num_free_blocks(), 8)
        # Freed in reverse: tail block 3 is first in the eviction order (after never-used blocks).
        order = [b.block_id for b in self.pool.free_block_queue.get_all_free_blocks()]
        self.assertEqual(order[-4:], [3, 2, 1, 0])

    def test_allocate_fails_when_full(self):
        req = Request("big", list(range(40)))
        self.assertIsNone(self.mgr.allocate_slots(req, 40))  # needs 10 blocks, pool has 8
        self.assertEqual(self.pool.get_num_free_blocks(), 8)

    def test_prefix_hits(self):
        a = Request("a", list(range(12)))
        self.mgr.allocate_slots(a, 12)
        a.num_computed_tokens = 12
        b = Request("b", list(range(12)) + [50])
        blocks, n = self.mgr.get_computed_blocks(b)
        self.assertEqual(n, 12)                           # all 3 full blocks shared
        self.assertEqual([x.block_id for x in blocks], self.mgr.get_block_ids("a"))
        self.mgr.allocate_slots(b, 1, blocks)
        self.assertEqual([x.ref_cnt for x in blocks], [2, 2, 2])
        # Never the WHOLE prompt: an identical 12-token prompt reuses only 2 blocks.
        c = Request("c", list(range(12)))
        _, n_c = self.mgr.get_computed_blocks(c)
        self.assertEqual(n_c, 8)

    def test_hit_after_free(self):
        a = Request("a", list(range(8)))
        self.mgr.allocate_slots(a, 8)
        self.mgr.free(a)                                  # free+cached
        b = Request("b", list(range(8)) + [1])
        blocks, n = self.mgr.get_computed_blocks(b)
        self.assertEqual(n, 8)
        free_before = self.pool.get_num_free_blocks()
        self.mgr.allocate_slots(b, 1, blocks)             # touch 2 + 1 new block
        self.assertEqual(self.pool.get_num_free_blocks(), free_before - 3)


if __name__ == "__main__":
    unittest.main()
