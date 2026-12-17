import asyncio
import logging
import os
import threading
import time
import unittest
from unittest.mock import patch

import httpx

from demo.settings import MockModel
from llm_runner.runner_core import BatchExecutionError, LangChainRetryRunnerV2
from llm_runner.runner_runtime import CallLimiter, current_request


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_and_merge(self):
        for sync in (True, False):
            r = LangChainRetryRunnerV2(
                MockModel(1),
                max_retries=1,
                retry_delay_seconds=0,
                batch_chunk_size=2,
                failed_batch_retries=1,
                raise_on_failure=True,
            )
            prompts = ["x", "[recover]", "[fail]", "x"]
            with (
                self.assertLogs("llm_runner", logging.INFO) as logs,
                self.assertRaises(BatchExecutionError) as raised,
            ):
                if sync:
                    r.batch(prompts)
                else:
                    await r.abatch(prompts)
            self.assertEqual(raised.exception.failed_indices, [2])
            self.assertEqual(raised.exception.failures[0].attempts, 4)
            self.assertEqual(raised.exception.results[0], raised.exception.results[3])
            self.assertIsNotNone(raised.exception.results[1])
            self.assertIn("retry_success=1", logs.output[-1])

    async def test_sync_and_async_share_capacity(self):
        lock = threading.Lock()
        active = peak = 0

        def mark(delta):
            nonlocal active, peak
            with lock:
                active += delta
                peak = max(peak, active)

        class Model:
            def invoke(self, value, **kwargs):
                mark(1)
                try:
                    time.sleep(0.02)
                    return value
                finally:
                    mark(-1)

            async def ainvoke(self, value, **kwargs):
                mark(1)
                try:
                    await asyncio.sleep(0.02)
                    return value
                finally:
                    mark(-1)

        shared = CallLimiter(2)
        a = LangChainRetryRunnerV2(Model(), limiter=shared)
        b = LangChainRetryRunnerV2(Model(), limiter=shared)
        items = list(range(8))
        results = await asyncio.gather(asyncio.to_thread(a.batch, items), b.abatch(items))
        self.assertEqual(results, [items, items])
        self.assertEqual((peak, active), (2, 0))

    async def test_cancel_releases_slot(self):
        started = asyncio.Event()
        stopped = asyncio.Event()

        class Model:
            async def ainvoke(self, value, **kwargs):
                if value == "slow":
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.set()
                return value

        r = LangChainRetryRunnerV2(Model(), global_max_concurrency=1)
        task = asyncio.create_task(r.abatch(["slow", "queued"]))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())
        self.assertEqual(await asyncio.wait_for(r.abatch(["ok"]), 2), ["ok"])

    async def test_api_sync_bridge_and_async_route(self):
        with patch.dict(os.environ, {"MODEL_BACKEND": "mock"}):
            from demo import api
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"
        ) as client:
            created = []

            def record_runner():
                from demo.settings import make_runner
                runner = make_runner()
                created.append((runner, current_request()))
                return runner

            with patch.object(api.routes, "make_runner", side_effect=record_runner):
                for path in ("/batch", "/abatch"):
                    response = await client.post(path, json={"prompts": ["hello"]})
                    self.assertEqual(response.json()["results"], ["mock.ainvoke: hello"])
                    self.assertIsNone(current_request())
            self.assertEqual(len(created), 2)
            (a, event_a), (b, event_b) = created
            self.assertIsNot(a, b)
            self.assertIsNotNone(event_a)
            self.assertIsNotNone(event_b)
            self.assertIsNot(event_a, event_b)
            self.assertIs(a.runnable, b.runnable)
            self.assertIsNotNone(a.limiter)
            self.assertIs(a.limiter, b.limiter)

    async def test_mixed_api_requests_share_limit(self):
        from demo import api, settings
        active = peak = 0

        class Model:
            async def ainvoke(self, prompt, **kwargs):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0.03)
                    return prompt
                finally:
                    active -= 1

        with patch.object(settings, "_MODEL", Model()), patch.object(
            settings, "_LIMITER", CallLimiter(2)
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.app), base_url="http://test"
            ) as client:
                responses = await asyncio.gather(*(
                    client.post(route, json={"prompts": [str(i)]})
                    for i, route in enumerate(["/batch", "/abatch"] * 4)
                ))
        self.assertEqual((peak, active), (2, 0))
        self.assertEqual([r.json()["results"] for r in responses], [[str(i)] for i in range(8)])

    async def test_one_service_many_batches_uses_one_limit(self):
        from demo import api, settings
        active = peak = started = 0
        release = asyncio.Event()
        full = asyncio.Event()

        class Model:
            async def ainvoke(self, prompt, **kwargs):
                nonlocal active, peak, started
                started += 1
                active += 1
                peak = max(peak, active)
                if active == 100:
                    full.set()
                try:
                    await release.wait()
                    return prompt
                finally:
                    active -= 1

        groups = [[f"{i}/{j}" for j in range(20)] for i in range(25)]
        with patch.object(settings, "_MODEL", Model()), patch.object(
            settings, "_LIMITER", CallLimiter(100)
        ), patch.dict(os.environ, {"BATCH_CONCURRENCY": "5", "BATCH_CHUNK_SIZE": "10"}):
            job = asyncio.create_task(api.process_groups(groups))
            try:
                await asyncio.wait_for(full.wait(), 5)
                self.assertEqual((active, started), (100, 100))
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(job, 10), groups)
            self.assertEqual((started, peak, active), (500, 100, 0))

    async def test_mixed_routes_keep_original_indices(self):
        from demo.api import app

        with patch("demo.settings._MODEL", MockModel(2)), patch.dict(
            os.environ, {"FAILED_BATCH_RETRIES": "1"}
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                for mode in ("sync", "async", "nested", None):
                    result = await client.post(
                        "/mixed" if mode else "/nested", params={"mode": mode} if mode else {},
                        json={"prompts": ["  A  ", "[fail]", "A"]},
                    )
                    self.assertEqual(result.raise_for_status().json(), {
                        "status": "partial_failure",
                        "results": ["mock.ainvoke: A", None, "mock.ainvoke: A"],
                        "failed_indices": [1],
                    })

    async def test_mixed_disconnect_cancels_before_save(self):
        from demo.api import app

        for mode in ("sync", "async", "nested", None):
            started = asyncio.Event()
            stopped = asyncio.Event()
            calls = []

            class SlowModel:
                async def ainvoke(self, prompt, **kwargs):
                    calls.append(prompt)
                    started.set()
                    try:
                        await asyncio.sleep(10)
                    finally:
                        stopped.set()

            body = b'{"prompts":["first","second"]}'
            incoming = asyncio.Queue()
            incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})

            async def send(message):
                pass

            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": "/mixed" if mode else "/nested",
                "query_string": f"mode={mode}".encode() if mode else b"",
                "headers": [(b"content-type", b"application/json")],
            }
            with patch("demo.settings._MODEL", SlowModel()), patch.dict(
                os.environ, {"BATCH_CONCURRENCY": "1"}
            ), patch("demo.mixed.save_results") as save:
                async with asyncio.timeout(4):
                    job = asyncio.create_task(app(scope, incoming.get, send))
                    await started.wait()
                    incoming.put_nowait({"type": "http.disconnect"})
                    await job
                self.assertTrue(stopped.is_set())
                self.assertEqual(calls, ["first"])
                save.assert_not_awaited()

    async def test_lifespan_routes_and_dependency_scope(self):
        from demo.api import lifespan_app as app
        from llm_runner.fastapi_batch import stop_on_disconnect

        for _ in range(2):
            async with app.router.lifespan_context(app):
                for path in ("/batch", "/abatch", "/mixed", "/nested", "/health"):
                    matches = [r for r in app.routes if r.path == path]
                    self.assertEqual(len(matches), 1)
                    deps = matches[0].dependant.dependencies
                    count = sum(d.call is stop_on_disconnect for d in deps)
                    self.assertEqual(count, 0 if path == "/health" else 1)
                with patch("demo.settings._MODEL", MockModel(1)):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://test"
                    ) as client:
                        result = await client.post("/mixed", json={"prompts": ["A"]})
                        self.assertEqual(result.raise_for_status().json()["results"], ["mock.ainvoke: A"])
