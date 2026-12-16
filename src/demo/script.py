"""Run with python -m demo.script. No FastAPI imports."""

import asyncio

from .settings import configure_logging, make_runner

def main():
    configure_logging()
    runner = make_runner()
    prompts = ["서울의 수도권 교통을 한 문장으로 설명해줘.", "렌즈의 원리를 설명해줘."]
    print("batch", runner.batch(prompts))
    print("abatch", asyncio.run(runner.abatch(prompts)))


if __name__ == "__main__":
    main()
