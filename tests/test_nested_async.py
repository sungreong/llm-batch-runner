"""Real HTTP disconnect across async -> AnyIO worker -> async -> abatch."""

import asyncio
import socket
import threading
import unittest
from functools import partial

import anyio
import httpx
import pandas as pd
import uvicorn
from fastapi import APIRouter, FastAPI
from starlette.concurrency import run_in_threadpool

from llm_runner.fastapi_batch import disconnect_dependency
from llm_runner.runner_core import LangChainRetryRunnerV2
from llm_runner.runner_runtime import CallLimiter, current_request


class NestedAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_required(self):
        # Calling a sync helper directly does not create an AnyIO worker.
        def helper():
            return anyio.from_thread.run(asyncio.sleep, 0)

        with self.assertRaisesRegex(RuntimeError, "AnyIO worker thread"):
            helper()
        await run_in_threadpool(helper)

    async def test_disconnect_and_other_request(self):
        loop = asyncio.get_running_loop()
        thread = threading.get_ident()
        limiter = CallLimiter(2)
        started = asyncio.Event()
        waiting = asyncio.Event()
        done = asyncio.Event()
        calls, cancelled, saved = [], [], []
        contexts = {}

        class Model:
            async def ainvoke(self, prompt, **kwargs):
                calls.append(prompt)
                if prompt.startswith("A"):
                    if len(calls) == 2:
                        started.set()
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        cancelled.append(prompt)
                        raise
                return prompt

        model = Model()

        def make_runner(model):
            return LangChainRetryRunnerV2(
                model, limiter=limiter, max_concurrency=2, max_retries=0,
                failed_batch_retries=0, raise_on_failure=True,
            )

        async def process_v1_v1(*, model, df):
            self.assertIs(asyncio.get_running_loop(), loop)
            self.assertIs(current_request(), contexts[df.iloc[0, 0]])
            if df.iloc[0, 0] == "B1":
                waiting.set()
            return await make_runner(model).abatch(df["prompt"].tolist())

        def process_v1(*, model, df):
            self.assertNotEqual(threading.get_ident(), thread)
            self.assertIs(current_request(), contexts[df.iloc[0, 0]])
            return anyio.from_thread.run(partial(process_v1_v1, model=model, df=df))

        async def process(data):
            contexts[data[0]] = current_request()
            df = pd.DataFrame({"prompt": data})
            result = await run_in_threadpool(process_v1, model=model, df=df)
            saved.append(data[0])
            return result

        router = APIRouter(dependencies=[disconnect_dependency()])

        @router.post("/summary")
        async def api(data: list[str]):
            try:
                return await process(data)
            finally:
                if data[0] == "A1":
                    done.set()

        app = FastAPI()
        app.include_router(router)
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error", ws="none"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            serving = asyncio.create_task(server.serve(sockets=[sock]))
            tasks = []
            try:
                async with asyncio.timeout(8), httpx.AsyncClient(
                    base_url=url, trust_env=False
                ) as client:
                    while not server.started:
                        await asyncio.sleep(0.01)
                    a = asyncio.create_task(client.post(
                        "/summary", json=[f"A{i}" for i in range(1, 9)]
                    ))
                    tasks.append(a)
                    await started.wait()
                    b = asyncio.create_task(client.post("/summary", json=["B1", "B2"]))
                    tasks.append(b)
                    await waiting.wait()
                    self.assertCountEqual(calls, ["A1", "A2"])
                    a.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await a
                    await done.wait()
                    self.assertEqual((await b).raise_for_status().json(), ["B1", "B2"])
                    self.assertTrue(contexts["A1"].is_set())
                    self.assertFalse(contexts["B1"].is_set())
                    self.assertCountEqual(calls, ["A1", "A2", "B1", "B2"])
                    self.assertCountEqual(cancelled, ["A1", "A2"])
                    self.assertEqual(saved, ["B1"])
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                server.should_exit = True
                await serving


if __name__ == "__main__":
    unittest.main(verbosity=2)
