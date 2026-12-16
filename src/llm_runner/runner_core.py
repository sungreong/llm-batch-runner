"""LangChain 동기/비동기 공용 Runner. 일반 스크립트에서 사용:

    from llm_runner.runner_core import BatchExecutionError, CallLimiter, LangChainRetryRunnerV2
    runner = LangChainRetryRunnerV2(llm, max_concurrency=2, global_max_concurrency=3)
    results = runner.batch(prompts)
    # async 함수 안에서는 await runner.abatch(prompts)

batch/abatch 전용 옵션:
    runner = LangChainRetryRunnerV2(
        llm, max_retries=2, failed_batch_retries=1, raise_on_failure=True
    )
    try:
        results = runner.batch(prompts)
    except BatchExecutionError as exc:
        # exc.results는 성공 결과를 포함한 원래 순서의 목록입니다.
        # exc.failed_indices 및 exc.failures의 index는 0부터 시작합니다.
        # Airflow에서 실패로 처리하려면 예외를 다시 올리세요.
        raise

한 항목당 최대 호출 수는 (1 + max_retries) * (1 + failed_batch_retries)입니다.
실패 항목 재처리는 모든 청크를 처리한 다음 시작합니다. should_stop이 요청한
중단은 완료된 결과를 반환하며, 연결 종료와 취소는 그대로 전파됩니다.
결과는 메모리에만 보존되므로 작업 재시작 시에는 별도 저장소가 필요합니다.

로그는 llm_runner 로거에서 출력합니다. INFO는 배치 통계, DEBUG는 공용 자리 대기 건별
상세 정보, WARNING은 연결 종료와 최종 미해결 항목을 포함합니다.
slot_wait_total_s는 여러 호출의 대기 시간 합계이며 배치 경과 시간과 다릅니다.
failed_indices는 원래 입력 기준(0부터 시작) 최대 50개입니다.

global_max_concurrency는 같은 Runner를 사용하는 모든 호출의 합계입니다.
여러 Runner를 묶으려면 공통 객체 shared = CallLimiter(3)를 한 번 만들고
각 생성자에 limiter=shared를 전달합니다. 서로 다른 프로세스끼리는 공유되지
않습니다. 제한은 개별 invoke/ainvoke 동안만 유지하며 재시도 대기 중에는 반환합니다.
동기 호출을 이벤트 루프에서 직접 실행하면 비동기 작업이 진행할 수 없습니다.
"""

from __future__ import annotations

import ast
import asyncio
import email.utils
import math
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter, sleep
from typing import Any, Generic, TypeVar
from uuid import uuid4

import anyio
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda

if __package__:
    from . import runner_runtime as runtime
else:
    import runner_runtime as runtime

T = TypeVar("T")
CallLimiter = runtime.CallLimiter
BatchAbortedError = runtime.BatchAbortedError
client_disconnected = runtime.client_disconnected
logger = runtime.logger
_log = runtime.log


class EmptyContentError(ValueError):
    """Raised when an LLM response has no usable content."""


class OutputTokenLimitError(RuntimeError):
    """Raised when generation stopped because the output token limit was reached."""


@dataclass(frozen=True)
class FailedJob:
    """One unresolved input. attempts counts model calls across all passes."""

    index: int
    request_id: str
    attempts: int
    error: Exception


class BatchExecutionError(RuntimeError):
    """Raised after all passes, with partial results in original input order."""

    def __init__(self, results: list[Any], failures: list[FailedJob]) -> None:
        self.results = results
        self.failures = sorted(failures, key=lambda failure: failure.index)
        self.failed_indices = [failure.index for failure in self.failures]
        super().__init__(f"전체 {len(results)}건 중 {len(failures)}건 최종 실패")

    def __reduce__(self):
        return type(self), (self.results, self.failures)


@dataclass
class _Job:
    index: int
    prompt: Any
    request_id: str
    attempts: int = 0
    error: Exception | None = None


@dataclass
class _Chunk:
    positions: Sequence[int]
    jobs: list[_Job]


def _chunk_jobs(prompts: Sequence[Any] | _Chunk, prefix: str) -> list[_Job]:
    if isinstance(prompts, _Chunk):
        return prompts.jobs
    return [_Job(i, prompt, f"{prefix}{uuid4()}") for i, prompt in enumerate(prompts)]


@dataclass(frozen=True)
class _Success:
    value: Any
    attempts: int
    elapsed_seconds: float


def identity_parser(value: T) -> T:
    """Return any normal, structured, or already-processed output unchanged."""
    return value


def literal_content_parser(content: Any) -> Any:
    """Safely parse Python-literal content while preserving non-string values."""
    if isinstance(content, str):
        return ast.literal_eval(content)
    return content


def _normalize_output(response: Any) -> Any:
    """Extract message content, but preserve structured/processed chain outputs."""
    if response is None:
        raise EmptyContentError("Runnable response is None")
    if isinstance(response, BaseMessage):
        if response.content is None:
            raise EmptyContentError("LLM response content is None")
        return response.content
    return response


def _output_token_limit_reached(response: Any) -> bool:
    """Detect a truncated ChatOpenAI response, including ``include_raw`` output."""
    if isinstance(response, BaseMessage):
        return response.response_metadata.get("finish_reason") == "length"
    if isinstance(response, Mapping):
        raw = response.get("raw")
        parsing_error = response.get("parsing_error")
        return _output_token_limit_reached(raw) or (
            isinstance(parsing_error, Exception) and _is_output_token_limit_exception(parsing_error)
        )
    return False


def _is_output_token_limit_exception(exc: Exception) -> bool:
    """Conservatively identify output truncation without matching context overflow."""
    if exc.__class__.__name__ == "LengthFinishReasonError":
        return True
    message = str(exc).lower()
    return (
        "length limit was reached" in message
        or "finish_reason='length'" in message
        or 'finish_reason="length"' in message
    )


_RETRYABLE_EXCEPTION_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "ConflictError",
    "InternalServerError",
    "PoolTimeout",
    "RateLimitError",
    "ReadTimeout",
    "TimeoutException",
    "WriteTimeout",
}

_NON_RETRYABLE_EXCEPTION_NAMES = {
    "AuthenticationError",
    "BadRequestError",
    "ContentFilterFinishReasonError",
    "NotFoundError",
    "PermissionDeniedError",
    "UnprocessableEntityError",
}


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _exception_status_code(exc: BaseException) -> int | None:
    for current in _exception_chain(exc):
        status_code = getattr(current, "status_code", None)
        if isinstance(status_code, int):
            return status_code
        response = getattr(current, "response", None)
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status
    return None


def _classify_exception(exc: Exception) -> str:
    if isinstance(exc, BatchAbortedError):
        return "batch_aborted"
    if _is_output_token_limit_exception(exc):
        return "output_token_limit"
    if isinstance(exc, EmptyContentError):
        return "empty_content"

    message = str(exc).lower()
    if "context length" in message or "context window" in message:
        return "context_length"

    names = {current.__class__.__name__ for current in _exception_chain(exc)}
    if "AuthenticationError" in names:
        return "authentication"
    if "PermissionDeniedError" in names:
        return "permission"
    if "ContentFilterFinishReasonError" in names:
        return "content_filter"
    if "RateLimitError" in names:
        return "rate_limit"
    if names & {
        "APITimeoutError",
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }:
        return "timeout"
    if names & {"APIConnectionError", "ConnectError"}:
        return "connection"

    status_code = _exception_status_code(exc)
    if status_code is not None:
        return f"http_{status_code}"
    if "OutputParserException" in names or isinstance(exc, (SyntaxError, ValueError)):
        return "parse_error"
    return exc.__class__.__name__


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, BatchAbortedError):
        return False
    if _is_output_token_limit_exception(exc) or isinstance(exc, EmptyContentError):
        return True

    message = str(exc).lower()
    if "context length" in message or "context window" in message:
        return False

    names = {current.__class__.__name__ for current in _exception_chain(exc)}
    if names & _NON_RETRYABLE_EXCEPTION_NAMES:
        return False
    if names & _RETRYABLE_EXCEPTION_NAMES:
        return True

    status_code = _exception_status_code(exc)
    if status_code is not None:
        return status_code in {408, 409, 429} or status_code >= 500

    # Preserve retries for parser errors and unknown transient Runnable failures.
    return True


def _is_batch_fatal_exception(exc: Exception) -> bool:
    names = {current.__class__.__name__ for current in _exception_chain(exc)}
    status_code = _exception_status_code(exc)
    return bool(names & {"AuthenticationError", "PermissionDeniedError"}) or (
        status_code in {401, 403}
    )


class _BatchRun(Generic[T]):
    """Per-call state shared by the sync and async drivers, never by requests."""

    def __init__(self, prompts: Sequence[Any], prefix: str) -> None:
        self.prompts = prompts
        self.prefix = prefix
        self.results: list[T | None] = []
        self.failures: dict[int, FailedJob] = {}
        self.stats = runtime.BatchStats(len(prompts))
        self.first_failed = 0

    @contextmanager
    def logged(self) -> Iterator[None]:
        with runtime.track_batch(self.stats):
            try:
                _log.info("전체 배치 시작 total=%d", len(self.prompts))
                yield
            except BatchExecutionError:
                raise  # finish() already emitted the summary.
            except BaseException as exc:
                _log.warning("배치 중단 reason=%s %s", type(exc).__name__, self.stats.snapshot())
                raise

    def chunks(self, size: int | None, retries: int) -> Iterator[_Chunk]:
        pending: Sequence[int] = range(len(self.prompts))
        size = size or len(pending) or 1
        for round_no in range(retries + 1):
            if round_no:
                pending = sorted(
                    index
                    for index, failure in self.failures.items()
                    if _is_retryable_exception(failure.error)
                )
                if not pending:
                    break
                with self.stats.lock:
                    self.stats.completed -= len(pending)
                _log.info("실패 항목 재처리 round=%d jobs=%d", round_no, len(pending))
            for start in range(0, len(pending), size):
                positions = pending[start : start + size]
                jobs = []
                for local, index in enumerate(positions):
                    prior = self.failures.get(index)
                    jobs.append(
                        _Job(
                            index=local,
                            prompt=self.prompts[index],
                            request_id=prior.request_id if prior else f"{self.prefix}{uuid4()}",
                            attempts=prior.attempts if prior else 0,
                        )
                    )
                if len(pending) > size:
                    _log.info("청크 시작 start=%d size=%d total=%d", start, len(jobs), len(pending))
                yield _Chunk(positions, jobs)
            if round_no == 0:
                self.first_failed = len(self.failures)

    def merge(self, chunk: _Chunk, values: list[T | None]) -> None:
        for index, job, value in zip(chunk.positions, chunk.jobs, values, strict=True):
            if index == len(self.results):
                self.results.append(value)
            else:
                self.results[index] = value
            if job.error is None:
                self.failures.pop(index, None)
            else:
                self.failures[index] = FailedJob(index, job.request_id, job.attempts, job.error)

    def finish(self, strict: bool) -> list[T | None]:
        runtime.check_disconnect()
        failed = len(self.failures)
        log_summary = _log.warning if failed else _log.info
        log_summary(
            "전체 배치 종료 %s first_success=%d first_failed=%d retry_success=%d "
            "final_success=%d final_failed=%d failed_indices=%s failure_types=%s",
            self.stats.snapshot(),
            len(self.results) - self.first_failed,
            self.first_failed,
            self.first_failed - failed,
            len(self.results) - failed,
            failed,
            sorted(self.failures)[:50],
            dict(Counter(_classify_exception(f.error) for f in self.failures.values())),
        )
        if strict and self.failures:
            raise BatchExecutionError(self.results, list(self.failures.values()))
        return self.results


def _retry_after_seconds(exc: Exception) -> float | None:
    for current in _exception_chain(exc):
        response = getattr(current, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            continue

        retry_after_ms = headers.get("retry-after-ms")
        if retry_after_ms is not None:
            try:
                return max(0.0, float(retry_after_ms) / 1000.0)
            except (TypeError, ValueError):
                pass

        retry_after = headers.get("retry-after")
        if retry_after is None:
            continue
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            try:
                retry_date = email.utils.parsedate_to_datetime(retry_after)
                return max(0.0, retry_date.timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return None


def _retry_delay(
    exc: Exception,
    *,
    attempt: int,
    base_seconds: float,
    backoff_multiplier: float,
    jitter_ratio: float,
    max_seconds: float | None,
) -> tuple[float, str]:
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        delay = retry_after
        source = "retry_after"
    else:
        delay = base_seconds * (backoff_multiplier ** (attempt - 1))
        if delay and jitter_ratio:
            delay *= random.uniform(1 - jitter_ratio, 1 + jitter_ratio)
        source = "backoff"
    if max_seconds is not None:
        delay = min(delay, max_seconds)
    return max(0.0, delay), source


def _resolve_initial_max_tokens(runnable: Any, configured: int | None) -> int | None:
    """Use an explicit value, otherwise find max_tokens in a wrapped Runnable."""
    if configured is not None:
        return configured

    pending = [runnable]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)

        value = getattr(current, "max_tokens", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value

        bound = getattr(current, "bound", None)
        if bound is not None:
            pending.append(bound)

        for attribute in ("steps", "middle"):
            children = getattr(current, attribute, None)
            if isinstance(children, (list, tuple)):
                pending.extend(children)

        parallel_steps = getattr(current, "steps__", None)
        if isinstance(parallel_steps, Mapping):
            pending.extend(parallel_steps.values())

    return None


def _next_max_tokens(
    current: int,
    *,
    multiplier: float,
    limit: int | None,
) -> int:
    increased = max(current + 1, math.ceil(current * multiplier))
    return min(increased, limit) if limit is not None else increased


def _server_max_tokens(
    exc: Exception,
    *,
    safety_margin: int,
) -> tuple[int, str] | None:
    """Extract an output-token ceiling reported by an OpenAI-compatible server."""
    texts: list[str] = []
    for current in _exception_chain(exc):
        texts.append(str(current))
        body = getattr(current, "body", None)
        if body is not None:
            texts.append(str(body))
        response = getattr(current, "response", None)
        response_text = getattr(response, "text", None)
        if response_text:
            texts.append(str(response_text))

    text = " ".join(texts).lower().replace(",", "")
    explicit_patterns = (
        (
            r"(?:supports?|allows?)\s+(?:at most|up to)\s+(\d+)\s+"
            r"(?:completion|output)?\s*tokens?"
        ),
        (
            r"(?:max_tokens|max_completion_tokens|max_output_tokens).*?"
            r"(?:must be|should be|at most|maximum(?: allowed)?(?: value)?(?: is|:)?|<=)"
            r"\s*(\d+)"
        ),
        (
            r"maximum\s+(?:number\s+of\s+)?(?:completion|output)\s+tokens?\s+"
            r"(?:allowed\s+)?(?:is|:)\s*(\d+)"
        ),
    )
    for pattern in explicit_patterns:
        match = re.search(pattern, text)
        if match:
            return max(1, int(match.group(1))), "server_explicit_limit"

    context_match = re.search(r"maximum context length is\s+(\d+)\s+tokens?", text)
    prompt_match = re.search(
        r"(?:messages? resulted in|prompt contains(?: at least)?|prompt_tokens[=:])"
        r"\s*(\d+)\s*(?:input\s+)?tokens?",
        text,
    ) or re.search(r"(\d+)\s+in (?:the )?messages", text)
    if context_match and prompt_match:
        available = int(context_match.group(1)) - int(prompt_match.group(1))
        safe_available = available - safety_margin
        return (safe_available, "server_context_calculation") if safe_available > 0 else None
    return None


def _warn_if_native_retries_enabled(runnable: Any) -> None:
    """Warn when a directly supplied ChatOpenAI may retry inside our retry loop."""
    if not hasattr(runnable, "max_retries"):
        return
    native_max_retries = runnable.max_retries
    if native_max_retries != 0:
        effective = 2 if native_max_retries is None else native_max_retries
        _log.warning(
            "runnable 내부 max_retries=%s(실효값=%s)가 활성화되어 외부 재시도와 "
            "중복될 수 있습니다. ChatOpenAI 생성 시 max_retries=0을 권장합니다.",
            native_max_retries,
            effective,
        )


def batch_invoke_with_retries(
    llm: Any,
    prompts: Sequence[Any] | _Chunk,
    *,
    request_id_prefix: str = "GAI-VE-BATCH-CCC-TEST-SUMMARY-",
    max_concurrency: int = 5,
    max_retries: int = 2,
    retry_delay_seconds: float = 1.0,
    backoff_multiplier: float = 2.0,
    retry_jitter_ratio: float = 0.25,
    max_retry_delay_seconds: float | None = 60.0,
    request_timeout_seconds: float | None = None,
    content_parser: Callable[[Any], T] = identity_parser,
    extra_headers: Mapping[str, str] | None = None,
    increase_max_tokens_on_retry: bool = False,
    initial_max_tokens: int | None = None,
    max_tokens_multiplier: float = 1.5,
    max_tokens_limit: int | None = None,
    use_max_tokens_limit_on_final_retry: bool = True,
    adjust_max_tokens_from_server_error: bool = True,
    server_token_safety_margin: int = 16,
    limiter: CallLimiter | None = None,
) -> list[T | None]:
    """Invoke prompts concurrently and return results in input order.

    ``max_retries`` is the number of retries after the initial call. Therefore,
    ``max_retries=2`` permits at most three attempts per prompt. Exceptions,
    missing/``None`` content, and parser failures are retried. A job that still
    fails is represented by ``None`` in the returned list.

    The generated request ID is reused for every attempt of the same job.
    ``extra_headers`` are copied and ``X-Request-ID`` is set by this function.
    """
    _validate_options(
        max_concurrency=max_concurrency,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
        backoff_multiplier=backoff_multiplier,
        increase_max_tokens_on_retry=increase_max_tokens_on_retry,
        initial_max_tokens=initial_max_tokens,
        max_tokens_multiplier=max_tokens_multiplier,
        max_tokens_limit=max_tokens_limit,
        server_token_safety_margin=server_token_safety_margin,
        retry_jitter_ratio=retry_jitter_ratio,
        max_retry_delay_seconds=max_retry_delay_seconds,
        request_timeout_seconds=request_timeout_seconds,
    )
    _warn_if_native_retries_enabled(llm)
    resolved_max_tokens = _resolve_initial_max_tokens(llm, initial_max_tokens)
    if increase_max_tokens_on_retry and resolved_max_tokens is None:
        raise ValueError(
            "initial_max_tokens is required when the runnable does not expose max_tokens"
        )

    jobs = _chunk_jobs(prompts, request_id_prefix)
    results: list[T | None] = [None] * len(jobs)
    total_attempts = max_retries + 1
    abort_event = threading.Event()
    # Capture explicitly before LangChain dispatches to worker threads.
    stop = runtime.current_request()

    def call_one(job: _Job) -> _Success:
        job_started = perf_counter()
        current_max_tokens = resolved_max_tokens
        effective_max_tokens_limit = max_tokens_limit
        server_limit_adjustments = 0
        for attempt in range(1, total_attempts + 1):
            if stop is not None and stop.is_set():
                raise BatchAbortedError("Client disconnected")
            if abort_event.is_set():
                raise BatchAbortedError("batch aborted after an authentication/permission failure")
            attempt_started = perf_counter()
            try:
                headers = dict(extra_headers or {})
                headers["X-Request-ID"] = job.request_id
                invoke_kwargs: dict[str, Any] = {"extra_headers": headers}
                if request_timeout_seconds is not None:
                    invoke_kwargs["timeout"] = request_timeout_seconds
                if increase_max_tokens_on_retry and current_max_tokens is not None:
                    invoke_kwargs["max_tokens"] = current_max_tokens
                with limiter.slot(stop) if limiter is not None else nullcontext():
                    if abort_event.is_set():
                        raise BatchAbortedError("Batch aborted")
                    job.attempts += 1
                    with runtime.model_call():
                        response = llm.invoke(job.prompt, **invoke_kwargs)
                if stop is not None and stop.is_set():
                    raise BatchAbortedError("Client disconnected")
                if _output_token_limit_reached(response):
                    raise OutputTokenLimitError("generation reached finish_reason='length'")
                value = content_parser(_normalize_output(response))
                return _Success(
                    value=value,
                    attempts=attempt,
                    elapsed_seconds=perf_counter() - job_started,
                )
            except BatchAbortedError:
                raise
            except Exception as exc:
                if stop is not None and stop.is_set():
                    raise BatchAbortedError("Client disconnected") from None
                attempt_elapsed = perf_counter() - attempt_started
                job_elapsed = perf_counter() - job_started
                token_limit_issue = _is_output_token_limit_exception(exc)
                error_type = _classify_exception(exc)
                server_limit = (
                    _server_max_tokens(
                        exc,
                        safety_margin=server_token_safety_margin,
                    )
                    if increase_max_tokens_on_retry
                    and adjust_max_tokens_from_server_error
                    and server_limit_adjustments < 1
                    else None
                )
                if server_limit is not None:
                    server_limit_value, server_limit_source = server_limit
                    server_limit_adjustments += 1
                    effective_max_tokens_limit = (
                        server_limit_value
                        if effective_max_tokens_limit is None
                        else min(effective_max_tokens_limit, server_limit_value)
                    )
                if not _is_retryable_exception(exc) and server_limit is None:
                    if _is_batch_fatal_exception(exc):
                        abort_event.set()
                    _log.error(
                        "재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                        "error_type=%s attempt_elapsed=%.3fs job_elapsed=%.3fs error=%s",
                        job.index + 1,
                        len(jobs),
                        job.request_id,
                        attempt,
                        total_attempts,
                        error_type,
                        attempt_elapsed,
                        job_elapsed,
                        exc,
                        exc_info=True,
                    )
                    raise
                if attempt >= total_attempts:
                    _log.error(
                        "최종 실패 %d/%d request_id=%s attempts=%d/%d "
                        "attempt_elapsed=%.3fs job_elapsed=%.3fs error=%s",
                        job.index + 1,
                        len(jobs),
                        job.request_id,
                        attempt,
                        total_attempts,
                        attempt_elapsed,
                        job_elapsed,
                        exc,
                        exc_info=True,
                    )
                    raise

                delay, delay_source = _retry_delay(
                    exc,
                    attempt=attempt,
                    base_seconds=retry_delay_seconds,
                    backoff_multiplier=backoff_multiplier,
                    jitter_ratio=retry_jitter_ratio,
                    max_seconds=max_retry_delay_seconds,
                )
                token_change = ""
                if server_limit is not None and current_max_tokens is not None:
                    next_max_tokens = min(current_max_tokens, server_limit_value)
                    if next_max_tokens == current_max_tokens:
                        _log.error(
                            "재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                            "error_type=server_max_tokens max_tokens=%d",
                            job.index + 1,
                            len(jobs),
                            job.request_id,
                            attempt,
                            total_attempts,
                            current_max_tokens,
                        )
                        raise
                    previous_max_tokens = current_max_tokens
                    current_max_tokens = next_max_tokens
                    token_change = (
                        f" max_tokens={previous_max_tokens}->{current_max_tokens}"
                        f" source={server_limit_source}"
                    )
                elif (
                    increase_max_tokens_on_retry
                    and token_limit_issue
                    and current_max_tokens is not None
                ):
                    previous_max_tokens = current_max_tokens
                    final_retry = attempt == total_attempts - 1
                    if (
                        final_retry
                        and use_max_tokens_limit_on_final_retry
                        and effective_max_tokens_limit is not None
                    ):
                        next_max_tokens = effective_max_tokens_limit
                        token_source = "final_retry_limit"
                    else:
                        next_max_tokens = _next_max_tokens(
                            current_max_tokens,
                            multiplier=max_tokens_multiplier,
                            limit=effective_max_tokens_limit,
                        )
                        token_source = "multiplier"
                    if next_max_tokens == current_max_tokens:
                        _log.error(
                            "재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                            "error_type=output_token_limit max_tokens_limit=%s 도달",
                            job.index + 1,
                            len(jobs),
                            job.request_id,
                            attempt,
                            total_attempts,
                            effective_max_tokens_limit,
                        )
                        raise
                    current_max_tokens = next_max_tokens
                    token_change = (
                        f" max_tokens={previous_max_tokens}->{current_max_tokens}"
                        f" source={token_source}"
                    )
                _log.warning(
                    "재시도 예정 %d/%d request_id=%s attempt=%d/%d "
                    "retries_left=%d attempt_elapsed=%.3fs job_elapsed=%.3fs "
                    "error_type=%s delay=%.2fs delay_source=%s%s error=%s",
                    job.index + 1,
                    len(jobs),
                    job.request_id,
                    attempt,
                    total_attempts,
                    total_attempts - attempt,
                    attempt_elapsed,
                    job_elapsed,
                    error_type,
                    delay,
                    delay_source,
                    token_change,
                    exc,
                )
                if delay:
                    if stop is None:
                        sleep(delay)
                    elif stop.wait(delay):
                        raise BatchAbortedError("Client disconnected") from None

        raise AssertionError("unreachable")

    runtime.check_disconnect()
    if not jobs:
        return results

    runner = RunnableLambda(call_one)
    batch_started = perf_counter()
    failure_types: Counter[str] = Counter()
    _log.info(
        "배치 시작 jobs=%d max_concurrency=%d max_retries=%d",
        len(jobs),
        max_concurrency,
        max_retries,
    )

    for batch_index, output in runner.batch_as_completed(
        jobs,
        config={"max_concurrency": max_concurrency},
        return_exceptions=True,
    ):
        runtime.check_disconnect()
        job = jobs[batch_index]
        runtime.record_completion()
        if isinstance(output, Exception):
            job.error = output.with_traceback(None)
            failure_types[_classify_exception(output)] += 1
            continue

        results[batch_index] = output.value
        _log.info(
            "완료 %d/%d request_id=%s attempts=%d/%d job_elapsed=%.3fs",
            batch_index + 1,
            len(jobs),
            job.request_id,
            output.attempts,
            total_attempts,
            output.elapsed_seconds,
        )

    runtime.check_disconnect()
    succeeded = len(jobs) - sum(failure_types.values())
    _log.info(
        "배치 종료 jobs=%d succeeded=%d failed=%d failure_types=%s batch_elapsed=%.3fs",
        len(jobs),
        succeeded,
        len(jobs) - succeeded,
        dict(failure_types),
        perf_counter() - batch_started,
    )
    return results


async def _ainvoke_job_with_retries(
    llm: Any,
    job: _Job,
    *,
    job_count: int,
    max_retries: int,
    retry_delay_seconds: float,
    backoff_multiplier: float,
    content_parser: Callable[[Any], T],
    extra_headers: Mapping[str, str] | None,
    increase_max_tokens_on_retry: bool,
    initial_max_tokens: int | None,
    max_tokens_multiplier: float,
    max_tokens_limit: int | None,
    retry_jitter_ratio: float,
    max_retry_delay_seconds: float | None,
    request_timeout_seconds: float | None,
    use_max_tokens_limit_on_final_retry: bool = True,
    adjust_max_tokens_from_server_error: bool = True,
    server_token_safety_margin: int = 16,
    abort_event: asyncio.Event | None = None,
    limiter: CallLimiter | None = None,
) -> _Success:
    total_attempts = max_retries + 1
    job_started = perf_counter()
    current_max_tokens = initial_max_tokens
    effective_max_tokens_limit = max_tokens_limit
    server_limit_adjustments = 0
    for attempt in range(1, total_attempts + 1):
        runtime.check_disconnect()
        if abort_event is not None and abort_event.is_set():
            raise BatchAbortedError("batch aborted after an authentication/permission failure")
        attempt_started = perf_counter()
        try:
            headers = dict(extra_headers or {})
            headers["X-Request-ID"] = job.request_id
            invoke_kwargs: dict[str, Any] = {"extra_headers": headers}
            if request_timeout_seconds is not None:
                invoke_kwargs["timeout"] = request_timeout_seconds
            if increase_max_tokens_on_retry and current_max_tokens is not None:
                invoke_kwargs["max_tokens"] = current_max_tokens
            async with limiter.async_slot() if limiter is not None else nullcontext():
                if abort_event is not None and abort_event.is_set():
                    raise BatchAbortedError("Batch aborted")
                job.attempts += 1
                with runtime.model_call():
                    response = await llm.ainvoke(job.prompt, **invoke_kwargs)
            if _output_token_limit_reached(response):
                raise OutputTokenLimitError("generation reached finish_reason='length'")
            value = content_parser(_normalize_output(response))
            return _Success(
                value=value,
                attempts=attempt,
                elapsed_seconds=perf_counter() - job_started,
            )
        except BatchAbortedError:
            raise
        except Exception as exc:
            attempt_elapsed = perf_counter() - attempt_started
            job_elapsed = perf_counter() - job_started
            token_limit_issue = _is_output_token_limit_exception(exc)
            error_type = _classify_exception(exc)
            server_limit = (
                _server_max_tokens(
                    exc,
                    safety_margin=server_token_safety_margin,
                )
                if increase_max_tokens_on_retry
                and adjust_max_tokens_from_server_error
                and server_limit_adjustments < 1
                else None
            )
            if server_limit is not None:
                server_limit_value, server_limit_source = server_limit
                server_limit_adjustments += 1
                effective_max_tokens_limit = (
                    server_limit_value
                    if effective_max_tokens_limit is None
                    else min(effective_max_tokens_limit, server_limit_value)
                )
            if not _is_retryable_exception(exc) and server_limit is None:
                if abort_event is not None and _is_batch_fatal_exception(exc):
                    abort_event.set()
                _log.error(
                    "비동기 재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                    "error_type=%s attempt_elapsed=%.3fs job_elapsed=%.3fs error=%s",
                    job.index + 1,
                    job_count,
                    job.request_id,
                    attempt,
                    total_attempts,
                    error_type,
                    attempt_elapsed,
                    job_elapsed,
                    exc,
                    exc_info=True,
                )
                raise
            if attempt >= total_attempts:
                _log.error(
                    "비동기 최종 실패 %d/%d request_id=%s attempts=%d/%d "
                    "attempt_elapsed=%.3fs job_elapsed=%.3fs error=%s",
                    job.index + 1,
                    job_count,
                    job.request_id,
                    attempt,
                    total_attempts,
                    attempt_elapsed,
                    job_elapsed,
                    exc,
                    exc_info=True,
                )
                raise

            delay, delay_source = _retry_delay(
                exc,
                attempt=attempt,
                base_seconds=retry_delay_seconds,
                backoff_multiplier=backoff_multiplier,
                jitter_ratio=retry_jitter_ratio,
                max_seconds=max_retry_delay_seconds,
            )
            token_change = ""
            if server_limit is not None and current_max_tokens is not None:
                next_max_tokens = min(current_max_tokens, server_limit_value)
                if next_max_tokens == current_max_tokens:
                    _log.error(
                        "비동기 재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                        "error_type=server_max_tokens max_tokens=%d",
                        job.index + 1,
                        job_count,
                        job.request_id,
                        attempt,
                        total_attempts,
                        current_max_tokens,
                    )
                    raise
                previous_max_tokens = current_max_tokens
                current_max_tokens = next_max_tokens
                token_change = (
                    f" max_tokens={previous_max_tokens}->{current_max_tokens}"
                    f" source={server_limit_source}"
                )
            elif (
                increase_max_tokens_on_retry
                and token_limit_issue
                and current_max_tokens is not None
            ):
                previous_max_tokens = current_max_tokens
                final_retry = attempt == total_attempts - 1
                if (
                    final_retry
                    and use_max_tokens_limit_on_final_retry
                    and effective_max_tokens_limit is not None
                ):
                    next_max_tokens = effective_max_tokens_limit
                    token_source = "final_retry_limit"
                else:
                    next_max_tokens = _next_max_tokens(
                        current_max_tokens,
                        multiplier=max_tokens_multiplier,
                        limit=effective_max_tokens_limit,
                    )
                    token_source = "multiplier"
                if next_max_tokens == current_max_tokens:
                    _log.error(
                        "비동기 재시도 안 함 %d/%d request_id=%s attempt=%d/%d "
                        "error_type=output_token_limit max_tokens_limit=%s 도달",
                        job.index + 1,
                        job_count,
                        job.request_id,
                        attempt,
                        total_attempts,
                        effective_max_tokens_limit,
                    )
                    raise
                current_max_tokens = next_max_tokens
                token_change = (
                    f" max_tokens={previous_max_tokens}->{current_max_tokens} source={token_source}"
                )
            _log.warning(
                "비동기 재시도 예정 %d/%d request_id=%s attempt=%d/%d "
                "retries_left=%d attempt_elapsed=%.3fs job_elapsed=%.3fs "
                "error_type=%s delay=%.2fs delay_source=%s%s error=%s",
                job.index + 1,
                job_count,
                job.request_id,
                attempt,
                total_attempts,
                total_attempts - attempt,
                attempt_elapsed,
                job_elapsed,
                error_type,
                delay,
                delay_source,
                token_change,
                exc,
            )
            if delay:
                await asyncio.sleep(delay)

    raise AssertionError("unreachable")


def _validate_options(
    *,
    max_concurrency: int,
    max_retries: int,
    retry_delay_seconds: float,
    backoff_multiplier: float,
    increase_max_tokens_on_retry: bool = False,
    initial_max_tokens: int | None = None,
    max_tokens_multiplier: float = 1.5,
    max_tokens_limit: int | None = None,
    retry_jitter_ratio: float = 0.25,
    max_retry_delay_seconds: float | None = 60.0,
    request_timeout_seconds: float | None = None,
    batch_chunk_size: int | None = None,
    server_token_safety_margin: int = 16,
) -> None:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")
    if retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds cannot be negative")
    if backoff_multiplier < 0:
        raise ValueError("backoff_multiplier cannot be negative")
    if not 0 <= retry_jitter_ratio <= 1:
        raise ValueError("retry_jitter_ratio must be between 0 and 1")
    if max_retry_delay_seconds is not None and max_retry_delay_seconds < 0:
        raise ValueError("max_retry_delay_seconds cannot be negative")
    if request_timeout_seconds is not None and request_timeout_seconds <= 0:
        raise ValueError("request_timeout_seconds must be greater than 0")
    if batch_chunk_size is not None and batch_chunk_size < 1:
        raise ValueError("batch_chunk_size must be at least 1")
    if server_token_safety_margin < 0:
        raise ValueError("server_token_safety_margin cannot be negative")
    if initial_max_tokens is not None and initial_max_tokens < 1:
        raise ValueError("initial_max_tokens must be at least 1")
    if increase_max_tokens_on_retry and max_tokens_multiplier <= 1:
        raise ValueError("max_tokens_multiplier must be greater than 1")
    if max_tokens_limit is not None and max_tokens_limit < 1:
        raise ValueError("max_tokens_limit must be at least 1")
    if (
        initial_max_tokens is not None
        and max_tokens_limit is not None
        and max_tokens_limit < initial_max_tokens
    ):
        raise ValueError("max_tokens_limit cannot be less than initial_max_tokens")


async def ainvoke_with_retries(
    llm: Any,
    prompt: Any,
    *,
    request_id: str | None = None,
    request_id_prefix: str = "GAI-VE-BATCH-CCC-TEST-SUMMARY-",
    max_retries: int = 2,
    retry_delay_seconds: float = 1.0,
    backoff_multiplier: float = 2.0,
    retry_jitter_ratio: float = 0.25,
    max_retry_delay_seconds: float | None = 60.0,
    request_timeout_seconds: float | None = None,
    content_parser: Callable[[Any], T] = identity_parser,
    extra_headers: Mapping[str, str] | None = None,
    increase_max_tokens_on_retry: bool = False,
    initial_max_tokens: int | None = None,
    max_tokens_multiplier: float = 1.5,
    max_tokens_limit: int | None = None,
    use_max_tokens_limit_on_final_retry: bool = True,
    adjust_max_tokens_from_server_error: bool = True,
    server_token_safety_margin: int = 16,
    limiter: CallLimiter | None = None,
) -> T | None:
    """Call ``ChatOpenAI.ainvoke`` with retries, returning ``None`` on failure."""
    _validate_options(
        max_concurrency=1,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
        backoff_multiplier=backoff_multiplier,
        increase_max_tokens_on_retry=increase_max_tokens_on_retry,
        initial_max_tokens=initial_max_tokens,
        max_tokens_multiplier=max_tokens_multiplier,
        max_tokens_limit=max_tokens_limit,
        retry_jitter_ratio=retry_jitter_ratio,
        max_retry_delay_seconds=max_retry_delay_seconds,
        request_timeout_seconds=request_timeout_seconds,
        server_token_safety_margin=server_token_safety_margin,
    )
    _warn_if_native_retries_enabled(llm)
    resolved_max_tokens = _resolve_initial_max_tokens(llm, initial_max_tokens)
    if increase_max_tokens_on_retry and resolved_max_tokens is None:
        raise ValueError(
            "initial_max_tokens is required when the runnable does not expose max_tokens"
        )
    job = _Job(
        index=0,
        prompt=prompt,
        request_id=request_id or f"{request_id_prefix}{uuid4()}",
    )
    try:
        output = await _ainvoke_job_with_retries(
            llm,
            job,
            job_count=1,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            backoff_multiplier=backoff_multiplier,
            content_parser=content_parser,
            extra_headers=extra_headers,
            increase_max_tokens_on_retry=increase_max_tokens_on_retry,
            initial_max_tokens=resolved_max_tokens,
            max_tokens_multiplier=max_tokens_multiplier,
            max_tokens_limit=max_tokens_limit,
            retry_jitter_ratio=retry_jitter_ratio,
            max_retry_delay_seconds=max_retry_delay_seconds,
            request_timeout_seconds=request_timeout_seconds,
            use_max_tokens_limit_on_final_retry=use_max_tokens_limit_on_final_retry,
            adjust_max_tokens_from_server_error=adjust_max_tokens_from_server_error,
            server_token_safety_margin=server_token_safety_margin,
            abort_event=None,
            limiter=limiter,
        )
    except Exception:  # noqa: BLE001 - preserve the single-call None contract
        runtime.check_disconnect()
        return None

    _log.info(
        "비동기 완료 1/1 request_id=%s attempts=%d/%d job_elapsed=%.3fs",
        job.request_id,
        output.attempts,
        max_retries + 1,
        output.elapsed_seconds,
    )
    return output.value


async def abatch_invoke_with_retries(
    llm: Any,
    prompts: Sequence[Any] | _Chunk,
    *,
    request_id_prefix: str = "GAI-VE-BATCH-CCC-TEST-SUMMARY-",
    max_concurrency: int = 5,
    max_retries: int = 2,
    retry_delay_seconds: float = 1.0,
    backoff_multiplier: float = 2.0,
    retry_jitter_ratio: float = 0.25,
    max_retry_delay_seconds: float | None = 60.0,
    request_timeout_seconds: float | None = None,
    content_parser: Callable[[Any], T] = identity_parser,
    extra_headers: Mapping[str, str] | None = None,
    increase_max_tokens_on_retry: bool = False,
    initial_max_tokens: int | None = None,
    max_tokens_multiplier: float = 1.5,
    max_tokens_limit: int | None = None,
    use_max_tokens_limit_on_final_retry: bool = True,
    adjust_max_tokens_from_server_error: bool = True,
    server_token_safety_margin: int = 16,
    limiter: CallLimiter | None = None,
) -> list[T | None]:
    """Run concurrent ``ChatOpenAI.ainvoke`` calls with ordered results.

    Individual ``ainvoke`` calls are used instead of one native ``abatch`` call
    so every prompt can retain its own ``X-Request-ID`` across retries.
    """
    _validate_options(
        max_concurrency=max_concurrency,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay_seconds,
        backoff_multiplier=backoff_multiplier,
        increase_max_tokens_on_retry=increase_max_tokens_on_retry,
        initial_max_tokens=initial_max_tokens,
        max_tokens_multiplier=max_tokens_multiplier,
        max_tokens_limit=max_tokens_limit,
        retry_jitter_ratio=retry_jitter_ratio,
        max_retry_delay_seconds=max_retry_delay_seconds,
        request_timeout_seconds=request_timeout_seconds,
        server_token_safety_margin=server_token_safety_margin,
    )
    _warn_if_native_retries_enabled(llm)
    resolved_max_tokens = _resolve_initial_max_tokens(llm, initial_max_tokens)
    if increase_max_tokens_on_retry and resolved_max_tokens is None:
        raise ValueError(
            "initial_max_tokens is required when the runnable does not expose max_tokens"
        )
    jobs = _chunk_jobs(prompts, request_id_prefix)
    results: list[T | None] = [None] * len(jobs)
    runtime.check_disconnect()
    if not jobs:
        return results

    semaphore = asyncio.Semaphore(max_concurrency)
    abort_event = asyncio.Event()
    total_attempts = max_retries + 1

    async def run_job(job: _Job) -> tuple[_Job, _Success | Exception]:
        async with semaphore:
            try:
                output = await _ainvoke_job_with_retries(
                    llm,
                    job,
                    job_count=len(jobs),
                    max_retries=max_retries,
                    retry_delay_seconds=retry_delay_seconds,
                    backoff_multiplier=backoff_multiplier,
                    content_parser=content_parser,
                    extra_headers=extra_headers,
                    increase_max_tokens_on_retry=increase_max_tokens_on_retry,
                    initial_max_tokens=resolved_max_tokens,
                    max_tokens_multiplier=max_tokens_multiplier,
                    max_tokens_limit=max_tokens_limit,
                    retry_jitter_ratio=retry_jitter_ratio,
                    max_retry_delay_seconds=max_retry_delay_seconds,
                    request_timeout_seconds=request_timeout_seconds,
                    use_max_tokens_limit_on_final_retry=use_max_tokens_limit_on_final_retry,
                    adjust_max_tokens_from_server_error=adjust_max_tokens_from_server_error,
                    server_token_safety_margin=server_token_safety_margin,
                    abort_event=abort_event,
                    limiter=limiter,
                )
                return job, output
            except Exception as exc:  # noqa: BLE001 - report failed items independently
                return job, exc

    batch_started = perf_counter()
    failure_types: Counter[str] = Counter()
    _log.info(
        "비동기 배치 시작 jobs=%d max_concurrency=%d max_retries=%d",
        len(jobs),
        max_concurrency,
        max_retries,
    )
    tasks = [asyncio.create_task(run_job(job)) for job in jobs]
    try:
        for completed in asyncio.as_completed(tasks):
            job, output = await completed
            runtime.record_completion()
            if isinstance(output, Exception):
                job.error = output.with_traceback(None)
                failure_types[_classify_exception(output)] += 1
                continue

            results[job.index] = output.value
            _log.info(
                "비동기 완료 %d/%d request_id=%s attempts=%d/%d job_elapsed=%.3fs",
                job.index + 1,
                len(jobs),
                job.request_id,
                output.attempts,
                total_attempts,
                output.elapsed_seconds,
            )
    finally:
        # asyncio.as_completed does not own or cancel its children.
        for task in tasks:
            if not task.done():
                task.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(*tasks, return_exceptions=True)

    runtime.check_disconnect()
    succeeded = len(jobs) - sum(failure_types.values())
    _log.info(
        "비동기 배치 종료 jobs=%d succeeded=%d failed=%d failure_types=%s batch_elapsed=%.3fs",
        len(jobs),
        succeeded,
        len(jobs) - succeeded,
        dict(failure_types),
        perf_counter() - batch_started,
    )
    return results


@dataclass(slots=True)
class LangChainRetryRunnerV2(Generic[T]):
    """Reusable configured runner for sync/async LangChain invocations.

    The wrapped object may be ``ChatOpenAI``, ``with_structured_output()``
    output, or another Runnable implementing ``invoke`` and ``ainvoke``.
    Configure the base ``ChatOpenAI`` with ``max_retries=0`` so this runner is
    the only retry layer.
    """

    runnable: Any
    request_id_prefix: str = "GAI-VE-BATCH-CCC-TEST-SUMMARY-"
    max_concurrency: int = 5
    max_retries: int = 2
    retry_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    retry_jitter_ratio: float = 0.25
    max_retry_delay_seconds: float | None = 60.0
    request_timeout_seconds: float | None = None
    batch_chunk_size: int | None = None
    content_parser: Callable[[Any], T] = identity_parser
    extra_headers: Mapping[str, str] | None = None
    increase_max_tokens_on_retry: bool = False
    initial_max_tokens: int | None = None
    max_tokens_multiplier: float = 1.5
    max_tokens_limit: int | None = None
    use_max_tokens_limit_on_final_retry: bool = True
    adjust_max_tokens_from_server_error: bool = True
    server_token_safety_margin: int = 16
    global_max_concurrency: int | None = None
    limiter: CallLimiter | None = None

    failed_batch_retries: int = 0
    raise_on_failure: bool = False

    def __post_init__(self) -> None:
        if type(self.failed_batch_retries) is not int or self.failed_batch_retries < 0:
            raise ValueError("failed_batch_retries must be a non-negative integer")
        if not isinstance(self.raise_on_failure, bool):
            raise ValueError("raise_on_failure must be a boolean")  # noqa: TRY004 - existing API
        if self.global_max_concurrency is not None:
            if self.limiter is not None:
                raise ValueError("Specify either global_max_concurrency or limiter")
            self.limiter = CallLimiter(self.global_max_concurrency)
        _validate_options(
            max_concurrency=self.max_concurrency,
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
            backoff_multiplier=self.backoff_multiplier,
            increase_max_tokens_on_retry=self.increase_max_tokens_on_retry,
            initial_max_tokens=self.initial_max_tokens,
            max_tokens_multiplier=self.max_tokens_multiplier,
            max_tokens_limit=self.max_tokens_limit,
            retry_jitter_ratio=self.retry_jitter_ratio,
            max_retry_delay_seconds=self.max_retry_delay_seconds,
            request_timeout_seconds=self.request_timeout_seconds,
            batch_chunk_size=self.batch_chunk_size,
            server_token_safety_margin=self.server_token_safety_margin,
        )
        resolved_max_tokens = _resolve_initial_max_tokens(self.runnable, self.initial_max_tokens)
        if self.increase_max_tokens_on_retry and resolved_max_tokens is None:
            raise ValueError(
                "initial_max_tokens is required when the runnable does not expose "
                "max_tokens (for example, with_structured_output wrappers)"
            )
        self.initial_max_tokens = resolved_max_tokens
        if self.extra_headers is not None:
            self.extra_headers = dict(self.extra_headers)

    def invoke(self, prompt: Any) -> T | None:
        """Synchronously invoke one input, returning ``None`` on final failure."""
        runtime.check_disconnect()
        return self._batch_once([prompt])[0]

    def batch(
        self,
        prompts: Sequence[Any],
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[T | None]:
        """Retry unresolved items after all chunks, preserving input order."""
        run: _BatchRun[T] = _BatchRun(prompts, self.request_id_prefix)
        with run.logged():
            for chunk in run.chunks(self.batch_chunk_size, self.failed_batch_retries):
                runtime.check_disconnect()
                if should_stop is not None and should_stop():
                    _log.info("배치 중단 reason=should_stop %s", run.stats.snapshot())
                    return run.results
                run.merge(chunk, self._batch_once(chunk))
            return run.finish(self.raise_on_failure)

    def _batch_once(self, prompts: Sequence[Any] | _Chunk) -> list[T | None]:
        event = runtime.current_request()
        if event is not None and callable(getattr(self.runnable, "ainvoke", None)):
            bridge = event.worker_bridge()
            if bridge is not None:
                return bridge(self._abatch_once, prompts)

        return batch_invoke_with_retries(
            self.runnable,
            prompts,
            request_id_prefix=self.request_id_prefix,
            max_concurrency=self.max_concurrency,
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
            backoff_multiplier=self.backoff_multiplier,
            content_parser=self.content_parser,
            extra_headers=self.extra_headers,
            increase_max_tokens_on_retry=self.increase_max_tokens_on_retry,
            initial_max_tokens=self.initial_max_tokens,
            max_tokens_multiplier=self.max_tokens_multiplier,
            max_tokens_limit=self.max_tokens_limit,
            retry_jitter_ratio=self.retry_jitter_ratio,
            max_retry_delay_seconds=self.max_retry_delay_seconds,
            request_timeout_seconds=self.request_timeout_seconds,
            use_max_tokens_limit_on_final_retry=self.use_max_tokens_limit_on_final_retry,
            adjust_max_tokens_from_server_error=self.adjust_max_tokens_from_server_error,
            server_token_safety_margin=self.server_token_safety_margin,
            limiter=self.limiter,
        )

    async def ainvoke(
        self,
        prompt: Any,
        *,
        request_id: str | None = None,
    ) -> T | None:
        """Asynchronously invoke one input, returning ``None`` on final failure."""
        return await ainvoke_with_retries(
            self.runnable,
            prompt,
            request_id=request_id,
            request_id_prefix=self.request_id_prefix,
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
            backoff_multiplier=self.backoff_multiplier,
            content_parser=self.content_parser,
            extra_headers=self.extra_headers,
            increase_max_tokens_on_retry=self.increase_max_tokens_on_retry,
            initial_max_tokens=self.initial_max_tokens,
            max_tokens_multiplier=self.max_tokens_multiplier,
            max_tokens_limit=self.max_tokens_limit,
            retry_jitter_ratio=self.retry_jitter_ratio,
            max_retry_delay_seconds=self.max_retry_delay_seconds,
            request_timeout_seconds=self.request_timeout_seconds,
            use_max_tokens_limit_on_final_retry=self.use_max_tokens_limit_on_final_retry,
            adjust_max_tokens_from_server_error=self.adjust_max_tokens_from_server_error,
            server_token_safety_margin=self.server_token_safety_margin,
            limiter=self.limiter,
        )

    async def abatch(
        self,
        prompts: Sequence[Any],
        *,
        should_stop: Callable[[], Awaitable[bool]] | None = None,
    ) -> list[T | None]:
        """Retry unresolved items after all chunks, preserving input order."""
        run: _BatchRun[T] = _BatchRun(prompts, self.request_id_prefix)
        with run.logged():
            for chunk in run.chunks(self.batch_chunk_size, self.failed_batch_retries):
                runtime.check_disconnect()
                if should_stop is not None and await should_stop():
                    _log.info("배치 중단 reason=should_stop %s", run.stats.snapshot())
                    return run.results
                run.merge(chunk, await self._abatch_once(chunk))
            return run.finish(self.raise_on_failure)

    async def _abatch_once(self, prompts: Sequence[Any] | _Chunk) -> list[T | None]:
        return await abatch_invoke_with_retries(
            self.runnable,
            prompts,
            request_id_prefix=self.request_id_prefix,
            max_concurrency=self.max_concurrency,
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
            backoff_multiplier=self.backoff_multiplier,
            content_parser=self.content_parser,
            extra_headers=self.extra_headers,
            increase_max_tokens_on_retry=self.increase_max_tokens_on_retry,
            initial_max_tokens=self.initial_max_tokens,
            max_tokens_multiplier=self.max_tokens_multiplier,
            max_tokens_limit=self.max_tokens_limit,
            retry_jitter_ratio=self.retry_jitter_ratio,
            max_retry_delay_seconds=self.max_retry_delay_seconds,
            request_timeout_seconds=self.request_timeout_seconds,
            use_max_tokens_limit_on_final_retry=self.use_max_tokens_limit_on_final_retry,
            adjust_max_tokens_from_server_error=self.adjust_max_tokens_from_server_error,
            server_token_safety_margin=self.server_token_safety_margin,
            limiter=self.limiter,
        )
