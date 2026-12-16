"""Show model calls per input for the two retry policies used in the article."""
import asyncio
from collections import Counter

from langchain_core.runnables import RunnableLambda

from demo.settings import MockModel
from llm_runner.runner_core import BatchExecutionError, LangChainRetryRunnerV2


class CountingModel(MockModel):
    def __init__(self):
        super().__init__(2)
        self.counts = Counter()

    async def ainvoke(self, prompt, **kwargs):
        self.counts[prompt] += 1
        return await super().ainvoke(prompt, **kwargs)


async def main():
    prompts = ["A", "[recover]", "[fail]", "D"]
    for attempts in (1, 3):
        model = CountingModel()

        async def call(item):
            # This fixture uses unique input labels as stable request IDs.
            return await model.ainvoke(item, extra_headers={"X-Request-ID": item})

        runnable = RunnableLambda(call)
        if attempts > 1:
            runnable = runnable.with_retry(
                retry_if_exception_type=(TimeoutError,),
                wait_exponential_jitter=False,
                stop_after_attempt=attempts,
            )
        results = await runnable.abatch(prompts, return_exceptions=True)
        actual = [model.counts[item] for item in prompts]
        failed = [i for i, result in enumerate(results) if isinstance(result, Exception)]
        print("LangChain", attempts, "calls", actual, "failed", failed)
        assert actual == [1, attempts, attempts, 1] and failed == [1, 2]
    for passes, counts, failed in [(0, [1, 3, 3, 1], [1, 2]), (1, [1, 4, 6, 1], [2])]:
        model = CountingModel()
        runner = LangChainRetryRunnerV2(
            model, max_retries=2, retry_delay_seconds=0,
            failed_batch_retries=passes, raise_on_failure=True,
        )
        try:
            await runner.abatch(prompts)
        except BatchExecutionError as exc:
            actual = [model.counts[item] for item in prompts]
            assert actual == counts and exc.failed_indices == failed
            print("passes", passes, "calls", actual, "failed", exc.failed_indices)
        else:
            raise AssertionError("Expected a permanent failure")


if __name__ == "__main__":
    asyncio.run(main())
