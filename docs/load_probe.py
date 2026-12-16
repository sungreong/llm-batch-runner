"""Local Uvicorn integration probe. Only the model is simulated."""
import asyncio
import socket

import httpx
from langchain_core.runnables import RunnableLambda
import uvicorn
from fastapi import Depends, FastAPI

from llm_runner.fastapi_batch import stop_on_disconnect
from llm_runner.runner_core import LangChainRetryRunnerV2
from llm_runner.runner_runtime import CallLimiter


class Probe:
    def __init__(self):
        self.release = asyncio.Event()
        self.started = []
        self.cancelled = []
        self.active = self.peak = 0

    async def ainvoke(self, item, **kwargs):
        self.started.append(item)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await self.release.wait()
            await asyncio.sleep(0.02)
            return item
        except asyncio.CancelledError:
            self.cancelled.append(item)
            raise
        finally:
            self.active -= 1


async def until(condition):
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.005)


async def scenario(count, mode):
    model = Probe()
    plain = mode == "langchain"
    runnable = RunnableLambda(model.ainvoke)
    capacity = 500 if plain or mode == "private" else 100
    limiter = CallLimiter(100)
    app = FastAPI(dependencies=[] if plain else [Depends(stop_on_disconnect, scope="function")])

    @app.post("/abatch")
    async def run(items: list[str]):
        if plain:
            return await runnable.abatch(items, config={"max_concurrency": 5})
        # Same per-request runner construction in both cases. Only the limiter differs.
        slots = CallLimiter(100) if mode == "private" else limiter
        runner = LangChainRetryRunnerV2(
            model, limiter=slots, max_concurrency=5, batch_chunk_size=10, max_retries=0,
        )
        return await runner.abatch(items)

    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server_task = asyncio.create_task(server.serve(sockets=[sock]))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/abatch"
        size = 500 // count
        inputs = [[f"{i}/{j}" for j in range(size)] for i in range(count)]
        try:
            await until(lambda: server.started)
            async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                jobs = [asyncio.create_task(client.post(url, json=row)) for row in inputs]
                try:
                    # White-box snapshot for this probe only. All calls use one event loop.
                    await until(lambda: model.active == min(capacity, 5 * count)
                                and len(limiter._waiting) == max(0, 5 * count - capacity))
                    waiting = len(limiter._waiting)
                    victim = None
                    if mode in ("active", "waiting"):
                        victim = next(i for i, row in enumerate(inputs)
                                      if all((x in model.started) == (mode == "active")
                                             for x in row))
                        jobs[victim].cancel()
                        await asyncio.gather(jobs[victim], return_exceptions=True)
                        await until(lambda: len(limiter._waiting) == waiting - size
                                    and model.active == 100)
                    model.release.set()
                    responses = await asyncio.gather(*jobs, return_exceptions=True)
                    for i, response in enumerate(responses):
                        if i != victim:
                            assert response.raise_for_status().json() == inputs[i]
                    assert not model.active and not limiter._waiting
                    assert model.peak == min(capacity, 5 * count)
                    assert len(model.started) == (495 if mode == "waiting" else 500)
                    assert sorted(model.cancelled) == (sorted(inputs[victim]) if mode == "active" else [])
                    print(count, mode, "peak", model.peak, "queued", waiting,
                          "started", len(model.started), "cancelled", len(model.cancelled),
                          "returned", len(model.started) - len(model.cancelled))
                finally:
                    model.release.set()
                    await asyncio.gather(*jobs, return_exceptions=True)
        finally:
            server.should_exit = True
            await server_task


async def main():
    await scenario(1, "langchain")
    await scenario(100, "langchain")
    await scenario(100, "private")
    await scenario(1, "keep")
    for mode in ("keep", "active", "waiting"):
        await scenario(100, mode)


if __name__ == "__main__":
    asyncio.run(main())
