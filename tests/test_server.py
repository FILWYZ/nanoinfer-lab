from __future__ import annotations

import unittest

from nanoinfer.server import _context_buckets, _power_buckets


class ServerBucketTest(unittest.TestCase):
    def test_power_buckets_include_non_power_runtime_limit(self) -> None:
        self.assertEqual(_power_buckets(5), (1, 2, 4, 5))

    def test_context_buckets_follow_block_size_and_runtime_limit(self) -> None:
        self.assertEqual(_context_buckets(96, 16), (16, 32, 64, 96))
        with self.assertRaisesRegex(ValueError, "divisible"):
            _context_buckets(100, 16)


if __name__ == "__main__":
    unittest.main()
