from __future__ import annotations

import unittest
from types import SimpleNamespace

from nanoinfer.observability import Histogram, NanoInferMetrics
from nanoinfer.scheduler import RequestStatus


class HistogramTest(unittest.TestCase):
    def test_percentile_and_prometheus_cumulative_buckets(self) -> None:
        histogram = Histogram((0.1, 0.5, 1.0))
        for value in (0.05, 0.2, 0.7, 2.0):
            histogram.observe(value)
        self.assertEqual(histogram.percentile(0.5), 0.7)
        lines = NanoInferMetrics._render_histogram("latency", histogram)
        self.assertIn('latency_bucket{le="0.1"} 1', lines)
        self.assertIn('latency_bucket{le="0.5"} 2', lines)
        self.assertIn('latency_bucket{le="+Inf"} 4', lines)
        self.assertIn("latency_count 4", lines)

    def test_counters_remain_exact_when_diagnostic_samples_are_bounded(self) -> None:
        histogram = Histogram((0.1, 1.0), max_samples=2)
        for value in (0.05, 0.5, 2.0):
            histogram.observe(value)
        self.assertEqual(tuple(histogram.values), (0.5, 2.0))
        self.assertEqual(histogram.count, 3)
        self.assertAlmostEqual(histogram.total, 2.55)
        lines = NanoInferMetrics._render_histogram("latency", histogram)
        self.assertIn('latency_bucket{le="0.1"} 1', lines)
        self.assertIn('latency_bucket{le="1"} 2', lines)


class RequestTimelineMetricsTest(unittest.TestCase):
    def test_ttft_tpot_e2e_queue_phase_and_batch_metrics(self) -> None:
        metrics = NanoInferMetrics(throughput_window_s=10.0)
        metrics.request_submitted("r1", 100.0)
        iteration = SimpleNamespace(
            input_tokens=8,
            processed_requests=2,
            prefill_groups=(SimpleNamespace(duration_s=0.03),),
            decode_groups=(SimpleNamespace(duration_s=0.01),),
        )
        metrics.observe_iteration(iteration, now_s=100.5)
        metrics.token_emitted("r1", 100.4)
        metrics.token_emitted("r1", 100.6)
        metrics.request_terminal(
            "r1",
            RequestStatus.FINISHED,
            now_s=101.0,
            queue_latency_s=0.1,
        )
        snapshot = metrics.snapshot()
        self.assertAlmostEqual(snapshot.ttft_s[0], 0.4)
        self.assertAlmostEqual(snapshot.tpot_s[0], 0.2)
        self.assertAlmostEqual(snapshot.e2e_s[0], 1.0)
        self.assertAlmostEqual(snapshot.queue_latency_s[0], 0.1)
        self.assertEqual(snapshot.prefill_latency_s, (0.03,))
        self.assertEqual(snapshot.decode_latency_s, (0.01,))
        self.assertEqual(snapshot.batch_sizes, (2.0,))
        self.assertEqual(snapshot.input_tokens, 8)
        self.assertEqual(snapshot.output_tokens, 2)
        self.assertNotIn("r1", metrics._timelines)

    def test_prometheus_render_contains_complete_runtime_surface(self) -> None:
        metrics = NanoInferMetrics()
        manager = SimpleNamespace(
            submitted_requests=2,
            completed_requests=1,
            failed_requests=1,
            cancelled_requests=0,
            timeout_requests=0,
            rejected_requests=3,
            active_requests=0,
            waiting_requests=0,
            running_requests=0,
            kv_used_tokens=0,
            kv_capacity_tokens=128,
            kv_utilization=0.0,
            graph_captures=1,
            graph_replays=4,
            graph_fallback_calls=0,
            gpu_memory_allocated_bytes=1024,
            gpu_memory_reserved_bytes=2048,
            current_batch_size=2,
            prefix_cache_entries=4,
            prefix_cache_cached_tokens=26,
            prefix_cache_hits=10,
            prefix_cache_misses=4,
            prefix_cache_evictions=1,
            prefix_cache_tail_bytes=4096,
            prefix_cache_single_hit_rejections=7,
        )
        rendered = metrics.render(manager, now_s=5.0)
        for name in (
            "nanoinfer_ttft_seconds_bucket",
            "nanoinfer_tpot_seconds_bucket",
            "nanoinfer_e2e_latency_seconds_bucket",
            "nanoinfer_queue_latency_seconds_bucket",
            "nanoinfer_prefill_latency_seconds_bucket",
            "nanoinfer_decode_latency_seconds_bucket",
            "nanoinfer_batch_size_observed_bucket",
            "nanoinfer_gpu_memory_allocated_bytes 1024",
            "nanoinfer_kv_capacity_tokens 128",
            "nanoinfer_requests_rejected_total 3",
            "nanoinfer_prefix_cache_hits_total 10",
            "nanoinfer_prefix_cache_cached_tokens 26",
            "nanoinfer_prefix_cache_single_hit_rejections_total 7",
        ):
            self.assertIn(name, rendered)


if __name__ == "__main__":
    unittest.main()
