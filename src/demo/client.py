"""Exercise all routes of the local mock server, including HTTP disconnect."""

import asyncio
import sys

import httpx


async def main(url):
    async with httpx.AsyncClient(base_url=url, timeout=20, trust_env=False) as client:
        info = (await client.get("/health")).raise_for_status().json()
        if info["backend"] != "mock":
            raise SystemExit("This demonstration requires MODEL_BACKEND=mock.")
        print(info)

        async def post(route, prompts):
            r = await client.post(route, json={"prompts": prompts})
            return r.raise_for_status().json()

        result = await post("/batch", ["A", "[recover]", "[fail]", "D"])
        print("Retry:", result)
        assert result["failed_indices"] == [2] and result["results"][1] is not None

        for route in ("/batch", "/abatch", "/mixed?mode=sync", "/mixed?mode=async", "/mixed?mode=nested", "/nested"):
            a = asyncio.create_task(post(route, ["[slow]"] * 12))
            await asyncio.sleep(0.3)
            b = asyncio.create_task(post(route, ["B1", "B2"]))
            a.cancel()
            await asyncio.gather(a, return_exceptions=True)
            assert a.cancelled()
            result = await asyncio.wait_for(b, timeout=3)
            assert result["results"] == ["mock.ainvoke: B1", "mock.ainvoke: B2"]
            print(route, "A disconnected, B completed:", result)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
