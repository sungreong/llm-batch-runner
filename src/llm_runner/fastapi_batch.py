"""FastAPI 일반 JSON API에 적용하는 예시:

    from fastapi import APIRouter
    from llm_runner.runner_core import LangChainRetryRunnerV2
    from llm_runner.fastapi_batch import disconnect_dependency

    router = APIRouter(dependencies=[disconnect_dependency()])
    runner = LangChainRetryRunnerV2(llm, request_timeout_seconds=30, global_max_concurrency=3)

    def service(items):
        return runner.batch(items)

    async def async_service(items):
        return await runner.abatch(items)

    @router.post("/sync")
    def sync_api(items: list[str]):
        return service(items)

    @router.post("/async")
    async def async_api(items: list[str]):
        return await async_service(items)

    # app.include_router(router)

FastAPI 0.116.1, AnyIO 4, asyncio. 기존 라우터의 dependencies에 한 번만 추가.
기존 라우터를 처음 포함할 때 include_router(..., dependencies=[...])에도 적용 가능.
일반 JSON 요청 전용. 본문 전체를 메모리에 캐시하므로 대용량 업로드, 폼,
스트리밍, 다른 receive 소비자(기존 request.is_disconnected 콜백 포함)와 혼용 금지.
stop_on_disconnect가 적용된 FastAPI def 경로에서는 Runner의 batch와 invoke가
AnyIO 작업 스레드에서 청크별 비동기 실행을 요청합니다. 동기 should_stop은
기존처럼 작업 스레드에서 실행됩니다. 일반 스크립트와 invoke 전용 모델은
동기 실행을 유지합니다. async def에서는 await runner.abatch(items)를 쓰세요.
동기 서비스 함수를 거쳐야 한다면 await anyio.to_thread.run_sync(service, items)를 사용하세요.
직접 만든 스레드에는 copy_context().run으로 컨텍스트를 전달해야 한다.

연결 종료 시 요청 처리를 취소한다. 동기 I/O는 완료 또는 타임아웃까지 남을 수
있으므로 클라이언트 자체 재시도를 끄고 유한한 timeout을 설정한다.
기존 should_stop은 독립적으로 청크 경계에서만 검사하며 완료된 앞부분을 반환한다.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

import anyio
from fastapi import Depends, HTTPException, Request

if __package__:
    from . import runner_runtime as runtime
else:
    import runner_runtime as runtime

client_disconnected = runtime.client_disconnected


class _FastAPIRequest(runtime.RequestStop):
    def worker_bridge(self) -> Callable | None:
        # Context propagation alone does not imply an AnyIO worker token.
        try:
            anyio.from_thread.check_cancelled()
        except RuntimeError:
            return None
        return anyio.from_thread.run


async def stop_on_disconnect(request: Request) -> AsyncIterator[None]:
    """Register with disconnect_dependency() on JSON routes."""
    await request.body()
    event = _FastAPIRequest()
    scope = anyio.CancelScope()

    async def listen() -> None:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                event.set()
                scope.cancel()
                event.log_disconnect()
                return

    with runtime.bind_request(event):
        # The watcher must outlive the scope it cancels.
        watcher = asyncio.create_task(listen())
        try:
            with scope:
                yield
            runtime.check_disconnect()
        except runtime.RequestCancelled as exc:
            raise HTTPException(status_code=499, detail="Client disconnected") from exc
        except asyncio.CancelledError:
            event.set()
            raise
        finally:
            watcher.cancel()
            with anyio.CancelScope(shield=True):
                (result,) = await asyncio.gather(watcher, return_exceptions=True)
                if isinstance(result, Exception):
                    runtime.log.error("연결 종료 감시 실패", exc_info=result)


def disconnect_dependency():
    """End the JSON watcher before sending the response on FastAPI 0.121+."""
    if "scope" in inspect.signature(Depends).parameters:
        return Depends(stop_on_disconnect, scope="function")
    return Depends(stop_on_disconnect)


class _DisconnectRequest(Protocol):
    async def is_disconnected(self) -> bool: ...


def should_stop(request: _DisconnectRequest) -> Callable[[], bool]:
    """Build a synchronous disconnect check for a FastAPI def route."""

    def check() -> bool:
        return anyio.from_thread.run(request.is_disconnected)

    return check


def async_should_stop(request: _DisconnectRequest) -> Callable[[], Awaitable[bool]]:
    """Return the async disconnect check for an async def route."""
    return request.is_disconnected
