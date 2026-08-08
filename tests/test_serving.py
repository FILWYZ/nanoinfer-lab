from __future__ import annotations

import asyncio
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from nanoinfer.api import _completion_stream, create_app
from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.continuous_batching import ContinuousBatchEngine
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig
from nanoinfer.serving import (
    AsyncRequestManager,
    ModelRunner,
    RequestCancelledError,
    RequestManagerConfig,
    RequestQueueFullError,
    RequestTimeoutError,
    ServingRequestError,
)


class TinyTokenizer:
    eos_token_id = None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (ord(character) % 30) for character in text] or [1]

    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        del skip_special_tokens
        return "".join(chr(65 + int(token_id) % 26) for token_id in token_ids)

    def apply_chat_template(
        self,
        messages,
        *,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        rendered = "|".join(
            f"{message['role']}:{message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "|assistant:"
        return self.encode(rendered)


def build_manager(
    config: RequestManagerConfig | None = None,
) -> AsyncRequestManager:
    model_config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    runtime = RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=4,
        max_sequence_length=64,
        cache_capacity_tokens=128,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=4,
    )
    executor = ReferenceExecutor(NanoInferModel(model_config).eval(), runtime)
    scheduler = FCFSScheduler(
        executor,
        SchedulerConfig(max_batch_size=4, max_num_tokens=64),
    )
    return AsyncRequestManager(
        ModelRunner(ContinuousBatchEngine(scheduler)),
        config=config or RequestManagerConfig(),
    )


class RequestManagerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.manager = build_manager()
        await self.manager.start()

    async def asyncTearDown(self) -> None:
        await self.manager.shutdown()

    async def test_result_and_stream_observe_the_same_ordered_tokens(self) -> None:
        handle = await self.manager.submit((1, 2, 3), max_new_tokens=3)

        async def collect_events():
            return [event async for event in handle.events()]

        events_task = asyncio.create_task(collect_events())
        result = await handle.result()
        events = await events_task
        streamed = tuple(
            event.token_id for event in events if event.token_id is not None
        )
        self.assertEqual(streamed, result.generated_token_ids)
        self.assertEqual(events[-1].finish_reason, "length")
        self.assertEqual(self.manager.snapshot().completed_requests, 1)

    async def test_multiple_async_requests_complete_without_resource_leak(self) -> None:
        handles = await asyncio.gather(
            self.manager.submit((1, 2), max_new_tokens=2),
            self.manager.submit((3, 4, 5), max_new_tokens=3),
            self.manager.submit((6,), max_new_tokens=1),
        )
        results = await asyncio.gather(*(handle.result() for handle in handles))
        self.assertEqual([len(result.generated_token_ids) for result in results], [2, 3, 1])
        self.assertEqual(self.manager.snapshot().active_requests, 0)
        cache = self.manager.runner.engine.executor.cache
        self.assertEqual(cache.metrics().allocated_blocks, 0)

    async def test_cancel_releases_running_request_and_reports_terminal_state(self) -> None:
        original_step = self.manager.runner.step

        def slow_step():
            time.sleep(0.01)
            return original_step()

        with mock.patch.object(self.manager.runner, "step", side_effect=slow_step):
            handle = await self.manager.submit((1, 2), max_new_tokens=40)
            cancelled = await self.manager.cancel(handle.request_id, "test cancellation")
            self.assertTrue(cancelled)
            with self.assertRaises(RequestCancelledError):
                await handle.result()
        snapshot = self.manager.snapshot()
        self.assertEqual(snapshot.cancelled_requests, 1)
        self.assertEqual(snapshot.active_requests, 0)
        self.assertEqual(self.manager.runner.engine.executor.cache.metrics().allocated_blocks, 0)

    async def test_queue_limit_applies_backpressure_before_scheduler_submit(self) -> None:
        await self.manager.shutdown()
        self.manager = build_manager(
            RequestManagerConfig(max_queue_size=1, default_timeout_s=60.0)
        )
        await self.manager.start()
        original_step = self.manager.runner.step

        def slow_step():
            time.sleep(0.02)
            return original_step()

        with mock.patch.object(self.manager.runner, "step", side_effect=slow_step):
            first = await self.manager.submit((1, 2), max_new_tokens=20)
            with self.assertRaises(RequestQueueFullError):
                await self.manager.submit((3, 4), max_new_tokens=2)
            await self.manager.cancel(first.request_id)
            with self.assertRaises(RequestCancelledError):
                await first.result()
        self.assertEqual(self.manager.snapshot().rejected_requests, 1)

    async def test_deadline_timeout_releases_kv_and_sets_timeout_metric(self) -> None:
        await self.manager.shutdown()
        self.manager = build_manager(
            RequestManagerConfig(max_queue_size=4, default_timeout_s=0.001)
        )
        await self.manager.start()
        handle = await self.manager.submit((1, 2, 3), max_new_tokens=20)
        with self.assertRaises(RequestTimeoutError):
            await handle.result()
        snapshot = self.manager.snapshot()
        self.assertEqual(snapshot.timeout_requests, 1)
        self.assertEqual(snapshot.active_requests, 0)
        self.assertEqual(self.manager.runner.engine.executor.cache.metrics().allocated_blocks, 0)

    async def test_decode_failure_surfaces_and_releases_all_resources(self) -> None:
        executor = self.manager.runner.engine.executor
        with mock.patch.object(
            executor,
            "decode",
            side_effect=RuntimeError("injected serving decode failure"),
        ):
            handle = await self.manager.submit((1, 2), max_new_tokens=3)
            with self.assertRaisesRegex(ServingRequestError, "injected"):
                await handle.result()
        self.assertEqual(self.manager.snapshot().failed_requests, 1)
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    async def test_graceful_shutdown_cancels_after_grace_and_releases_kv(self) -> None:
        await self.manager.shutdown()
        self.manager = build_manager(
            RequestManagerConfig(
                max_queue_size=4,
                default_timeout_s=60.0,
                shutdown_grace_s=0.001,
            )
        )
        await self.manager.start()
        original_step = self.manager.runner.step

        def slow_step():
            time.sleep(0.02)
            return original_step()

        with mock.patch.object(self.manager.runner, "step", side_effect=slow_step):
            handle = await self.manager.submit((1, 2), max_new_tokens=40)
            await self.manager.shutdown()
            with self.assertRaises(RequestCancelledError):
                await handle.result()
        self.assertFalse(self.manager.running)
        self.assertEqual(self.manager.snapshot().active_requests, 0)
        self.assertEqual(self.manager.runner.engine.executor.cache.metrics().allocated_blocks, 0)

    async def test_stream_generator_close_cancels_disconnected_client(self) -> None:
        original_step = self.manager.runner.step

        def slow_step():
            time.sleep(0.01)
            return original_step()

        with mock.patch.object(self.manager.runner, "step", side_effect=slow_step):
            handle = await self.manager.submit((1, 2), max_new_tokens=40)
            stream = _completion_stream(
                handle,
                TinyTokenizer(),
                "tiny-nanoinfer",
                self.manager,
            )
            first_chunk = await anext(stream)
            self.assertIn("text_completion", first_chunk)
            await stream.aclose()
            with self.assertRaises(RequestCancelledError):
                await handle.result()
        self.assertEqual(self.manager.snapshot().cancelled_requests, 1)
        self.assertEqual(self.manager.runner.engine.executor.cache.metrics().allocated_blocks, 0)


class OpenAIAPITest(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = build_manager()
        self.tokenizer = TinyTokenizer()
        self.app = create_app(self.manager, self.tokenizer, model_id="tiny-nanoinfer")

    def test_health_models_completion_and_metrics(self) -> None:
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            models = client.get("/v1/models").json()
            self.assertEqual(models["data"][0]["id"], "tiny-nanoinfer")
            response = client.post(
                "/v1/completions",
                json={
                    "model": "tiny-nanoinfer",
                    "prompt": "abc",
                    "max_tokens": 3,
                },
            )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["object"], "text_completion")
            self.assertEqual(body["usage"]["completion_tokens"], 3)
            metrics = client.get("/metrics").text
            self.assertIn("nanoinfer_requests_completed_total 1", metrics)
            self.assertIn("nanoinfer_ttft_seconds_count 1", metrics)
            self.assertIn("nanoinfer_e2e_latency_seconds_count 1", metrics)
            self.assertIn("nanoinfer_prefill_latency_seconds_count 1", metrics)
            self.assertIn("nanoinfer_gpu_memory_allocated_bytes", metrics)

    def test_chat_completion_and_sse_stream(self) -> None:
        with TestClient(self.app) as client:
            chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-nanoinfer",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                },
            )
            self.assertEqual(chat.status_code, 200)
            self.assertEqual(chat.json()["choices"][0]["message"]["role"], "assistant")

            with client.stream(
                "POST",
                "/v1/completions",
                json={
                    "model": "tiny-nanoinfer",
                    "prompt": "x",
                    "max_tokens": 2,
                    "stream": True,
                },
            ) as response:
                text = "".join(response.iter_text())
            self.assertEqual(response.status_code, 200)
            self.assertIn("text_completion", text)
            self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_unsupported_sampling_is_rejected_explicitly(self) -> None:
        with TestClient(self.app) as client:
            response = client.post(
                "/v1/completions",
                json={
                    "model": "tiny-nanoinfer",
                    "prompt": "x",
                    "temperature": 0.7,
                },
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("greedy", response.json()["detail"])

    def test_unknown_cancellation_is_404_and_governance_metrics_exist(self) -> None:
        with TestClient(self.app) as client:
            response = client.delete("/v1/requests/missing")
            metrics = client.get("/metrics").text
        self.assertEqual(response.status_code, 404)
        self.assertIn("nanoinfer_requests_cancelled_total", metrics)
        self.assertIn("nanoinfer_requests_timeout_total", metrics)
        self.assertIn("nanoinfer_requests_rejected_total", metrics)


if __name__ == "__main__":
    unittest.main()
