"""Run inside the demo container. No provider connection or API key needed."""
import asyncio
import socket
import threading
import time

import httpx
import uvicorn
from fastapi import APIRouter, FastAPI, Request
from langchain_openai import ChatOpenAI

from llm_runner.fastapi_batch import disconnect_dependency, should_stop
from llm_runner.runner_core import LangChainRetryRunnerV2
from llm_runner.runner_runtime import CallLimiter

app = FastAPI()
watch = [disconnect_dependency()]
prompts = [str(i) for i in range(8)]
started = []
cancelled = []
gate = threading.Event()


def reply():
    return httpx.Response(200, json={
        "id": "demo", "object": "chat.completion", "created": 1, "model": "mock",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
    })


def sync_call(request):
    started.append(request)
    if not gate.wait(5):
        raise TimeoutError("Client did not disconnect")
    time.sleep(0.15)
    return reply()


async def async_call(request):
    started.append(request)
    try:
        await asyncio.sleep(1)
    except asyncio.CancelledError:
        cancelled.append(request)
        raise
    return reply()


llm = ChatOpenAI(
    model="mock", base_url="http://127.0.0.1:1/v1", api_key="mock", max_retries=0,
    http_client=httpx.Client(transport=httpx.MockTransport(sync_call)),
    http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(async_call)),
)

shared = CallLimiter(100)


def make_runner():
    return LangChainRetryRunnerV2(llm, limiter=shared, max_concurrency=2, max_retries=0)


@app.get("/plain")
@app.get("/baseline", dependencies=watch)
def baseline():
    llm.batch(prompts, config={"max_concurrency": 2})
    return "done"


@app.get("/chunk-check")
def chunk_check(request: Request):
    # Reproduce the original boundary check without a competing receive watcher.
    runner = make_runner()
    check = should_stop(request)
    for start in range(0, len(prompts), 4):
        if check():
            break
        runner.batch(prompts[start:start + 4])
    return "done"


batch_router = APIRouter()


@batch_router.get("")
def wrapped():
    runner = make_runner()
    runner.batch(prompts)
    return "done"


parent = APIRouter()
parent.include_router(batch_router, prefix="/no-watch")
parent.include_router(batch_router, prefix="/wrapped", dependencies=watch)
app.include_router(parent)


async def main():
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(20), httpx.AsyncClient(base_url=url, trust_env=False) as client:
                while not server.started:
                    await asyncio.sleep(0.01)
                for path, expected in [
                    ("/plain", (8, 0)),
                    ("/baseline", (8, 0)),
                    ("/chunk-check", (4, 0)),
                    ("/no-watch", (8, 0)),
                    ("/wrapped", (2, 2)),
                ]:
                    started.clear()
                    cancelled.clear()
                    gate.clear()
                    pending = asyncio.create_task(client.get(path))
                    while len(started) < 2:
                        if pending.done():
                            raise RuntimeError(pending.result())
                        await asyncio.sleep(0.005)
                    at_disconnect = len(started)
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                    gate.set()
                    while server.server_state.tasks:
                        await asyncio.sleep(0.01)
                    print(path, "total", len(started), "after", len(started) - at_disconnect,
                          "cancelled", len(cancelled))
                    assert at_disconnect == 2 and (len(started), len(cancelled)) == expected
        finally:
            gate.set()
            server.should_exit = True
            await task


if __name__ == "__main__":
    asyncio.run(main())
