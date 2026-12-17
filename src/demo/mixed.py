"""Async SQLite I/O around a nested sync service or an async model call."""

import inspect
from collections.abc import Callable
from functools import partial
from typing import Any

import aiosqlite
import anyio
import pandas as pd
from starlette.concurrency import run_in_threadpool

from llm_runner.runner_core import BatchExecutionError
from llm_runner.runner_runtime import check_disconnect

from .settings import make_runner


async def execute(func: Callable[..., Any], *args, **kwargs):
    """Run a sync service in an AnyIO worker and await async services directly."""
    if inspect.iscoroutinefunction(func):
        return await func(*args, **kwargs)
    result = await run_in_threadpool(func, *args, **kwargs)
    # A sync decorator may hide the coroutine function.
    if inspect.isawaitable(result):
        return await result
    return result


def prepare_prompts(rows, *, strip):
    frame = pd.DataFrame.from_records(rows, columns=["idx", "prompt"])
    if strip:
        frame["prompt"] = frame["prompt"].str.strip()
    return frame["prompt"].tolist()


def run_model(prompts):
    check_disconnect()
    return make_runner().batch(prompts)


def sync_analysis(rows, *, strip):
    prompts = prepare_prompts(rows, strip=strip)
    return run_model(prompts)


async def async_analysis(rows, *, strip):
    prompts = await run_in_threadpool(prepare_prompts, rows, strip=strip)
    check_disconnect()
    return await make_runner().abatch(prompts)


async def process(rows, *, strip=True):
    return await run_in_threadpool(process_v1, rows, strip=strip)


def process_v1(rows, *, strip):
    prompts = prepare_prompts(rows, strip=strip)
    check_disconnect()
    return anyio.from_thread.run(partial(process_v1_v1, prompts=prompts))


async def process_v1_v1(*, prompts):
    check_disconnect()
    return await make_runner().abatch(prompts)


async def save_results(db, results, failed_indices):
    failed = set(failed_indices)
    check_disconnect()
    await db.executemany(
        "UPDATE documents SET result = ? WHERE idx = ?",
        [(value, i) for i, value in enumerate(results) if i not in failed],
    )
    check_disconnect()
    await db.commit()


async def process_documents(prompts: list[str], *, mode: str):
    # Each demo request owns its SQLite connection. Only plain rows go to workers.
    async with aiosqlite.connect(":memory:") as db:
        await db.execute(
            "CREATE TABLE documents (idx INTEGER PRIMARY KEY, prompt TEXT, result TEXT)"
        )
        await db.executemany(
            "INSERT INTO documents (idx, prompt) VALUES (?, ?)", enumerate(prompts)
        )
        await db.commit()
        rows = await db.execute_fetchall("SELECT idx, prompt FROM documents ORDER BY idx")
        analyze = {"sync": sync_analysis, "async": async_analysis, "nested": process}[mode]
        try:
            results = await execute(analyze, rows, strip=True)
            failed = []
        except BatchExecutionError as exc:
            results, failed = exc.results, exc.failed_indices

        await save_results(db, results, failed)
        saved = await db.execute_fetchall("SELECT result FROM documents ORDER BY idx")
        return [row[0] for row in saved], failed
