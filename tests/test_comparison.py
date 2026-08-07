from __future__ import annotations

import unittest

import torch

from nanoinfer.comparison import compare_tensors


class ComparisonTest(unittest.TestCase):
    def test_reports_max_mean_and_greedy_match(self) -> None:
        reference = torch.tensor([[[1.0, 0.0], [2.0, 1.0]]])
        candidate = torch.tensor([[[1.0, 0.0], [2.25, 1.0]]])
        report = compare_tensors(
            "logits",
            reference,
            candidate,
            atol=0.1,
            rtol=0.0,
            compare_greedy_tokens=True,
        )
        self.assertFalse(report.passed)
        self.assertTrue(report.greedy_token_match)
        self.assertEqual(report.max_absolute_error, 0.25)
        self.assertEqual(report.mean_absolute_error, 0.0625)

    def test_shape_mismatch_is_not_hidden(self) -> None:
        report = compare_tensors(
            "hidden",
            torch.zeros(2, 3),
            torch.zeros(3, 2),
            atol=0.0,
            rtol=0.0,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.max_absolute_error, float("inf"))


if __name__ == "__main__":
    unittest.main()
