"""HTTP handlers. Per-call runners share one model and limiter per process."""

import asyncio
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from llm_runner.runner_core import BatchExecutionError

from .mixed import process_documents
from .settings import BACKEND, GLOBAL_MAX_CONCURRENCY, make_runner

batch_router = APIRouter(tags=["Batch"])
mixed_router = APIRouter(tags=["Mixed"])
health_router = APIRouter(tags=["Health"])


class BatchInput(BaseModel):
    prompts: list[str] = Field(min_length=1, examples=[["첫 번째 질문", "두 번째 질문"]])


class BatchOutput(BaseModel):
    status: str
    results: list[str | None]
    failed_indices: list[int]


def response(results, failed=None):
    indices = failed or []
    status = "success"
    if indices:
        status = "failed" if len(indices) == len(results) else "partial_failure"
    return BatchOutput(status=status, results=results, failed_indices=indices)


def service(prompts):
    # This ordinary sync function does not need a Request argument.
    runner = make_runner()
    return runner.batch(prompts)


async def async_service(prompts):
    runner = make_runner()
    return await runner.abatch(prompts)


async def process_groups(groups: list[list[str]]):
    """Run independent batches in one service call, retaining input group order."""
    return await asyncio.gather(*(async_service(group) for group in groups))


@batch_router.post("/batch", response_model=BatchOutput)
def sync_batch(data: BatchInput):
    """동기 API에서 내부 비동기 실행. HTTP 200 응답의 status와 failed_indices를 확인하세요."""
    try:
        return response(service(data.prompts))
    except BatchExecutionError as exc:
        return response(exc.results, exc.failed_indices)


@batch_router.post("/abatch", response_model=BatchOutput)
async def async_batch(data: BatchInput):
    """비동기 API에서 직접 abatch 실행. 항목별 실패를 결과와 함께 반환합니다."""
    try:
        return response(await async_service(data.prompts))
    except BatchExecutionError as exc:
        return response(exc.results, exc.failed_indices)


@mixed_router.post("/mixed", response_model=BatchOutput)
async def mixed_batch(data: BatchInput, mode: Literal["sync", "async", "nested"] = "sync"):
    """SQLite 조회 → pandas 전처리 → 동기·비동기·중첩(nested) 배치 → 성공 결과 저장."""
    results, failed = await process_documents(data.prompts, mode=mode)
    return response(results, failed)


@health_router.get("/health")
async def health():
    """Checks the API process without calling the model."""
    runner = make_runner()
    return {
        "backend": BACKEND,
        "global_max_concurrency": GLOBAL_MAX_CONCURRENCY,
        "max_concurrency": runner.max_concurrency,
        "batch_chunk_size": runner.batch_chunk_size,
    }
