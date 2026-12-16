"""Check both FastAPI demo routes with a local mock backend only."""
import asyncio
import logging
import os

import httpx

os.environ.update(MODEL_BACKEND="mock", MAX_RETRIES="2", FAILED_BATCH_RETRIES="1")
from demo.api import app

logging.disable(logging.CRITICAL)


async def main():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://demo") as client:
        for route in ("/batch", "/abatch"):
            async def send(items):
                response = await client.post(route, json={"prompts": items})
                assert response.status_code == 200
                data = response.json()
                print(route, response.status_code, data["status"], data["failed_indices"])
                return data

            inputs = ["A", "[recover]", "[fail]", "D"]
            partial = await send(inputs)
            assert partial["status"] == "partial_failure"
            assert partial["failed_indices"] == [2]
            assert partial["results"] == [
                "mock.ainvoke: A", "mock.ainvoke: [recover]", None, "mock.ainvoke: D"
            ]
            # Only retry the unresolved inputs, keeping their original positions.
            positions = partial["failed_indices"]
            subset = await send([inputs[i] for i in positions])
            assert subset["status"] == "failed" and subset["failed_indices"] == [0]
            unresolved = [positions[i] for i in subset["failed_indices"]]
            assert unresolved == [2]
            # Simulate correcting the input before sending it one last time.
            inputs[2] = "C"
            fixed = await send([inputs[i] for i in unresolved])
            assert fixed["status"] == "success" and fixed["failed_indices"] == []
            merged = partial["results"].copy()
            for index, result in zip(unresolved, fixed["results"], strict=True):
                merged[index] = result
            assert merged == [f"mock.ainvoke: {x}" for x in inputs]


if __name__ == "__main__":
    asyncio.run(main())
