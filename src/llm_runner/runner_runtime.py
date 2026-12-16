"""Shared execution limits, cancellation signals and batch metrics.

Only standard library modules are needed. Bind one RequestStop per request
and share one CallLimiter among all runners that use the same capacity.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

logger = logging.getLogger("llm_runner")


class BatchAbortedError(RuntimeError):
    """Raised internally when a prior authentication failure aborts the batch."""


class RequestCancelled(RuntimeError):
    """The current request has been stopped by its owner."""


class BatchStats:
    """One batch, including its retry rounds. Workers update the same counters."""

    def __init__(self, total: int) -> None:
        self.batch_id = uuid4().hex
        self.total = total
        self.started = perf_counter()
        self.lock = threading.Lock()
        self.completed = self.active = self.calls = 0
        self.waits = 0
        self.wait_total = self.wait_max = 0.0

    def record_wait(self, seconds: float) -> None:
        with self.lock:
            self.waits += 1
            self.wait_total += seconds
            self.wait_max = max(self.wait_max, seconds)

    def snapshot(self) -> str:
        with self.lock:
            pending = self.total - self.completed - self.active
            return (
                f"total={self.total} completed={self.completed} in_progress={self.active} "
                f"pending={pending} calls={self.calls} slot_waits={self.waits} "
                f"slot_wait_total_s={self.wait_total:.3f} slot_wait_max_s={self.wait_max:.3f} "
                f"elapsed_s={perf_counter() - self.started:.3f}"
            )


_stats: ContextVar[BatchStats | None] = ContextVar("llm_batch_stats", default=None)


class _BatchLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        stats = _stats.get()
        if stats is not None:
            msg = f"batch_id={stats.batch_id} {msg}"
        return msg, kwargs


log = _BatchLogger(logger, {})


class RequestStop(threading.Event):
    """The listener starts before its batches, so share their live registry."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.batches: set[BatchStats] = set()

    def log_disconnect(self) -> None:
        with self.lock:
            batches = tuple(self.batches)
        if not batches:
            log.warning("클라이언트 연결 종료 active_batches=0")
        for stats in batches:
            log.warning("클라이언트 연결 종료 batch_id=%s %s", stats.batch_id, stats.snapshot())

    def worker_bridge(self) -> Callable | None:
        """An adapter may provide a worker-to-event-loop bridge."""
        return None


_stop_event: ContextVar[RequestStop | None] = ContextVar("llm_request_stop", default=None)


@contextmanager
def bind_request(event: RequestStop) -> Iterator[None]:
    token = _stop_event.set(event)
    try:
        yield
    finally:
        _stop_event.reset(token)


def current_request() -> RequestStop | None:
    return _stop_event.get()


def client_disconnected() -> bool:
    """직접 작성한 동기 루프에서도 요청 중단 여부를 검사할 수 있다."""
    event = _stop_event.get()
    return event is not None and event.is_set()


def check_disconnect() -> None:
    if client_disconnected():
        raise RequestCancelled("Client disconnected")


@contextmanager
def track_batch(stats: BatchStats) -> Iterator[None]:
    token = _stats.set(stats)
    event = current_request()
    if event is not None:
        with event.lock:
            event.batches.add(stats)
    try:
        yield
    finally:
        if event is not None:
            with event.lock:
                event.batches.discard(stats)
        _stats.reset(token)


@contextmanager
def model_call() -> Iterator[None]:
    stats = _stats.get()
    if stats is not None:
        with stats.lock:
            stats.active += 1
            stats.calls += 1
    try:
        yield
    finally:
        if stats is not None:
            with stats.lock:
                stats.active -= 1


def record_completion() -> None:
    stats = _stats.get()
    if stats is not None:
        with stats.lock:
            stats.completed += 1


class CallLimiter:
    """FIFO semaphore shared by threads and asyncio loops in one process.

    A concurrent Future represents one reservation. Lend a released slot to
    the oldest live waiter without blocking the event loop or using a worker
    thread for an async wait.
    """

    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._free = capacity
        self._lock = threading.Lock()
        self._waiting: OrderedDict[Future[None], None] = OrderedDict()

    def _reserve(self) -> Future[None] | None:
        with self._lock:
            if self._free:
                self._free -= 1
                return None
            ticket: Future[None] = Future()
            self._waiting[ticket] = None
            return ticket

    def _release(self) -> None:
        with self._lock:
            while self._waiting:
                ticket, _ = self._waiting.popitem(last=False)
                if ticket.set_running_or_notify_cancel():
                    break
            else:
                self._free += 1
                return
        # Notify outside the lock: completion may schedule callbacks.
        ticket.set_result(None)

    @staticmethod
    def _log_wait(started: float, outcome: str) -> None:
        elapsed = perf_counter() - started
        stats = _stats.get()
        if stats is not None:
            stats.record_wait(elapsed)
        log.debug("공유 실행 자리 대기 status=%s slot_wait_s=%.4f", outcome, elapsed)

    def _abandon(self, ticket: Future[None]) -> None:
        if ticket.cancel():
            with self._lock:
                self._waiting.pop(ticket, None)
        else:
            # The reservation was granted just as the waiter was cancelled.
            self._release()

    @contextmanager
    def slot(self, stop: threading.Event | None = None) -> Iterator[None]:
        ticket = self._reserve()
        if ticket is not None:
            started = perf_counter()
            try:
                if stop is None:
                    ticket.result()
                else:
                    while not stop.is_set():
                        try:
                            ticket.result(timeout=0.05)
                            break
                        except FutureTimeout:
                            continue
                    else:
                        raise BatchAbortedError("Client disconnected")
            except BaseException:
                self._abandon(ticket)
                self._log_wait(started, "cancelled")
                raise
        try:
            if ticket is not None:
                self._log_wait(started, "acquired")
            if stop is not None and stop.is_set():
                raise BatchAbortedError("Client disconnected")
            yield
        finally:
            self._release()

    @asynccontextmanager
    async def async_slot(self) -> AsyncIterator[None]:
        ticket = self._reserve()
        if ticket is not None:
            started = perf_counter()
            try:
                await asyncio.wrap_future(ticket)
            except BaseException:
                self._abandon(ticket)
                self._log_wait(started, "cancelled")
                raise
        try:
            if ticket is not None:
                self._log_wait(started, "acquired")
            check_disconnect()
            yield
        finally:
            self._release()
