"""동기 비즈니스 로직 안에서 비동기 LLM 결과가 필요한 경우."""

from fastapi import APIRouter

from .mixed import process_documents
from .routes import BatchInput, BatchOutput, response

# api.register_routes에서 상위 라우터가 연결 종료를 감시한다.
router = APIRouter(tags=["Nested"])


@router.post("/nested", response_model=BatchOutput)
async def nested_batch(data: BatchInput):
    """동기 전처리를 유지하면서 비동기 모델을 호출하고 성공 항목을 저장합니다."""
    # mixed.py에서 DB 조회 → process → process_v1(동기) → process_v1_v1(비동기)
    results, failed = await process_documents(data.prompts, mode="nested")
    return response(results, failed)
