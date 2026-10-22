import time
import unittest

from mini_vllm.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock, hash_block_tokens


class TestFreeKVCacheBlockQueue(unittest.TestCase):
    def make(self, n):
        blocks = [KVCacheBlock(i) for i in range(n)]
        return blocks, FreeKVCacheBlockQueue(blocks)

    def ids(self, q):
        return [b.block_id for b in q.get_all_free_blocks()]

    def test_initial_order_and_popleft(self):
        blocks, q = self.make(5)
        self.assertEqual(self.ids(q), [0, 1, 2, 3, 4])
        self.assertEqual(q.popleft().block_id, 0)
        self.assertEqual(q.num_free_blocks, 4)

    def test_remove_middle_relinks_neighbours(self):
        blocks, q = self.make(5)
        q.remove(blocks[2])
        self.assertEqual(self.ids(q), [0, 1, 3, 4])
        self.assertIs(blocks[1].next_free_block, blocks[3])
        self.assertIs(blocks[3].prev_free_block, blocks[1])
        self.assertIsNone(blocks[2].prev_free_block)
        self.assertEqual(q.num_free_blocks, 4)

    def test_append_goes_to_tail(self):
        blocks, q = self.make(3)
        b = q.popleft()
        q.append(b)
        self.assertEqual(self.ids(q), [1, 2, 0])

    def test_empty_popleft_raises(self):
        _, q = self.make(1)
        q.popleft()
        with self.assertRaises(ValueError):
            q.popleft()

    def test_remove_is_constant_time(self):
        # Removing 50k blocks from the middle must not scan the list (O(1) each).
        n = 100_000
        blocks, q = self.make(n)
        t0 = time.perf_counter()
        for b in blocks[n // 4: 3 * n // 4]:
            q.remove(b)
        elapsed = time.perf_counter() - t0
        self.assertEqual(q.num_free_blocks, n // 2)
        self.assertLess(elapsed, 1.0)  # an O(n) remove would take minutes


class TestBlockHash(unittest.TestCase):
    def test_chain(self):
        h0 = hash_block_tokens(None, [1, 2, 3, 4])
        self.assertIsInstance(h0, bytes)
        self.assertEqual(h0, hash_block_tokens(None, (1, 2, 3, 4)))
        h1a = hash_block_tokens(h0, [5, 6, 7, 8])
        h1b = hash_block_tokens(hash_block_tokens(None, [9, 9, 9, 9]), [5, 6, 7, 8])
        # Same tokens, different prefix -> different hash.
        self.assertNotEqual(h1a, h1b)


if __name__ == "__main__":
    unittest.main()
