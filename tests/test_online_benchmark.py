from __future__ import annotations

import asyncio
import time
import unittest

from nanoinfer.online_benchmark import (
    BackendGeneration,
    percentile,
    run_open_loop,
    summarize,
)


class FakeBackend:
    name = "fake"

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration:
        del request_id, prompt_token_ids
        started = time.perf_counter()
        timestamps = []
        for _ in range(max_new_tokens):
            await asyncio.sleep(0.0001)
            timestamps.append(time.perf_counter())
        return BackendGeneration(
            token_timestamps_s=tuple(timestamps),
            finished_at_s=time.perf_counter(),
            queue_latency_s=started - started,
        )


class FailingBackend:
    name = "failing"

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration:
        del request_id, prompt_token_ids, max_new_tokens
        raise RuntimeError("injected")


class SummaryTest(unittest.TestCase):
    def test_percentile_uses_linear_interpolation(self) -> None:
        self.assertEqual(percentile((1.0, 2.0, 3.0, 4.0), 0.5), 2.5)
        self.assertAlmostEqual(percentile((1.0, 2.0), 0.95), 1.95)

    def test_empty_summary_is_explicit(self) -> None:
        summary = summarize(())
        self.assertEqual(summary.count, 0)
        self.assertIsNone(summary.p99)


class OpenLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_open_loop_retains_token_and_latency_samples(self) -> None:
        result = await run_open_loop(
            FakeBackend(),
            ((1, 2), (3,)),
            request_rate=1_000.0,
            num_requests=4,
            max_new_tokens=3,
        )
        self.assertEqual(result.completed_requests, 4)
        self.assertEqual(result.failed_requests, 0)
        self.assertEqual(result.output_tokens, 12)
        self.assertEqual(result.ttft_s.count, 4)
        self.assertEqual(result.tpot_s.count, 8)
        self.assertEqual(result.queue_latency_s.count, 4)
        self.assertEqual(result.arrival_pattern, "deterministic_open_loop")

    async def test_failed_arrival_is_counted_instead_of_aborting_run(self) -> None:
        result = await run_open_loop(
            FailingBackend(),
            ((1,),),
            request_rate=1_000.0,
            num_requests=2,
            max_new_tokens=1,
        )
        self.assertEqual(result.completed_requests, 0)
        self.assertEqual(result.failed_requests, 2)
        self.assertIn("injected", result.traces[0].error or "")


if __name__ == "__main__":
    unittest.main()
