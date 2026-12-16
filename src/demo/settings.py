"""Configuration shared by the CLI and FastAPI examples."""

import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict

from llm_runner.runner_core import LangChainRetryRunnerV2
from llm_runner.runner_runtime import CallLimiter


class MockModel:
    """Deterministic test model. No network access or credentials needed."""

    def __init__(self, retries: int):
        self.retries = retries
        self.attempts = OrderedDict()
        self.lock = threading.Lock()

    def _answer(self, prompt, headers, path):
        if prompt == "[fail]":
            raise TimeoutError("Simulated timeout")
        if prompt == "[recover]":
            # The runner preserves this ID across retry passes.
            key = headers["X-Request-ID"]
            with self.lock:
                count = self.attempts.pop(key, 0) + 1
                if count <= self.retries + 1:
                    self.attempts[key] = count
                    if len(self.attempts) > 4096:
                        self.attempts.popitem(last=False)
                    raise TimeoutError("Simulated temporary timeout")
        return f"mock.{path}: {prompt}"

    def invoke(self, prompt, *, extra_headers, **kwargs):
        time.sleep(5 if prompt == "[slow]" else 0.03)
        return self._answer(prompt, extra_headers, "invoke")

    async def ainvoke(self, prompt, *, extra_headers, **kwargs):
        await asyncio.sleep(5 if prompt == "[slow]" else 0.03)
        return self._answer(prompt, extra_headers, "ainvoke")


def _make_model(backend: str, retries: int):
    if backend == "mock":
        model = MockModel(retries)
    elif backend == "vllm":
        from langchain_openai import ChatOpenAI

        if not os.getenv("VLLM_MODEL") or not os.getenv("VLLM_BASE_URL"):
            raise ValueError("Set VLLM_MODEL and VLLM_BASE_URL for vllm")
        model = ChatOpenAI(
            base_url=os.environ["VLLM_BASE_URL"],
            model=os.environ["VLLM_MODEL"],
            api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
            max_retries=0,
        )
    else:
        raise ValueError("MODEL_BACKEND must be mock or vllm")

    return model


# Worker-local resources. Reuse the HTTP client and one limit across all requests.
BACKEND = os.getenv("MODEL_BACKEND", "mock")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
GLOBAL_MAX_CONCURRENCY = int(os.getenv("GLOBAL_MAX_CONCURRENCY", "100"))
_MODEL = _make_model(BACKEND, MAX_RETRIES)
_LIMITER = CallLimiter(GLOBAL_MAX_CONCURRENCY)


def make_runner():
    """Create a separate runner for this service call, sharing only model and capacity."""
    return LangChainRetryRunnerV2(
        _MODEL,
        limiter=_LIMITER,
        max_concurrency=int(os.getenv("BATCH_CONCURRENCY", "5")),
        batch_chunk_size=int(os.getenv("BATCH_CHUNK_SIZE", "10")),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        max_retries=MAX_RETRIES,
        retry_delay_seconds=0.05 if BACKEND == "mock" else 1.0,
        failed_batch_retries=int(os.getenv("FAILED_BATCH_RETRIES", "1")),
        raise_on_failure=True,
    )


def configure_logging():
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("llm_runner").setLevel(logging.INFO)
