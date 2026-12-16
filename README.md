# FastAPI 동기·비동기 LLM 배치 예제

Docker Compose로 API 서버 한 개를 실행합니다. 기본값은 외부 API 요청이나 GPU가 필요 없는 모의 모델입니다. Docker Desktop의 Linux 컨테이너 환경에서 프로젝트 폴더로 이동해 실행하세요.

## 빠른 실행

```powershell
docker compose up -d --build --wait
docker compose exec -T api python -m demo.client
docker compose exec -T api python -m demo.script
docker compose exec -T api python -m unittest discover -s tests -v
```

- [Swagger UI](http://127.0.0.1:18080/docs)에서 두 엔드포인트를 호출할 수 있습니다.
- [상태 조회](http://127.0.0.1:18080/health)는 프로세스와 설정을 확인합니다. 모델 연결은 실제 배치 요청으로 확인하세요.
- `demo.client`는 기본 모의 설정에서 일부 실패와 두 경로의 연결 취소를 재현합니다. 의도적으로 오류 로그가 출력됩니다.
- `demo.script`는 API 서버를 거치지 않고 별도 프로세스에서 동기·비동기 모델 호출을 실행합니다. vLLM 설정 시 실제 모델을 호출합니다.

## PowerShell에서 요청 보내기

```powershell
$body = @{prompts = @("첫 번째 질문", "[recover]", "[fail]", "마지막 질문")} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:18080/batch" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($body)) -ContentType "application/json; charset=utf-8" | ConvertTo-Json
```

같은 JSON을 `POST /abatch`에도 보낼 수 있습니다. 기본 모의 설정에서 예상되는 결과는 다음과 같습니다.

```json
{
  "status": "partial_failure",
  "results": ["mock.ainvoke: 첫 번째 질문", "mock.ainvoke: [recover]", null, "mock.ainvoke: 마지막 질문"],
  "failed_indices": [2]
}
```

모의 전용 입력은 문자열 전체가 정확히 일치할 때만 동작합니다.

| 입력 | 모의 동작 |
| --- | --- |
| 일반 문자열 | 실행 경로와 함께 입력을 그대로 반환 |
| `[recover]` | 개별 재시도를 모두 소진한 뒤 실패 항목 재처리에서 성공 |
| `[fail]` | 매번 TimeoutError를 발생시켜 최종 실패 |
| `[slow]` | 약 5초 지연. 연결 종료 확인용 |

예제는 `raise_on_failure=True`로 실패 정보를 받아 HTTP 200 응답에 담습니다. `success`, `partial_failure`, `failed`를 구분하고 0부터 시작하는 `failed_indices`를 확인하세요. 일부 항목이 실패해도 성공한 결과는 유지됩니다. Airflow가 전체 작업을 재실행하면 성공한 항목이 중복될 수 있습니다. 이 예제에는 영구 저장 기능이 없습니다.

## 코드 구성

| 파일 | 역할 |
| --- | --- |
| [runner_core.py](src/llm_runner/runner_core.py) | LangChain 실행, 청크, 재시도, 응답 파싱, 원래 순서로 병합, BatchExecutionError |
| [runner_runtime.py](src/llm_runner/runner_runtime.py) | 표준 라이브러리로 구현한 CallLimiter, 요청별 Event와 ContextVar, 배치 통계 및 로거 |
| [fastapi_batch.py](src/llm_runner/fastapi_batch.py) | 연결 종료 감시, AnyIO 스레드 연동, HTTP 499 처리 |
| [api.py](src/demo/api.py) | FastAPI 동기·비동기 엔드포인트와 부분 실패 처리 |
| [settings.py](src/demo/settings.py) | 모델과 CallLimiter 공유, 함수 호출마다 Runner 생성 |
| [client.py](src/demo/client.py) | 실제 HTTP 연결 종료 및 다른 요청의 정상 처리 확인 |
| [script.py](src/demo/script.py) | 일반 스크립트 예시 |
| [test_runner.py](tests/test_runner.py) | 단위 테스트 및 API 테스트 |

기존 프로젝트에는 `src/llm_runner` 폴더를 가져오고 상위 `src`를 Python 모듈 경로로 사용합니다. 기존 단일 파일과 분리본의 ContextVar는 서로 다릅니다. Runner와 의존성은 반드시 같은 분리본에서 가져오세요.

```python
from fastapi import APIRouter, Depends
from llm_runner.runner_core import LangChainRetryRunnerV2, BatchExecutionError
from llm_runner.runner_runtime import CallLimiter
from llm_runner.fastapi_batch import stop_on_disconnect

router = APIRouter(dependencies=[Depends(stop_on_disconnect, scope="function")])
# llm은 사용 중인 ChatOpenAI 인스턴스입니다. 자체 max_retries는 0을 권장합니다.
shared = CallLimiter(100)

def make_runner():
    return LangChainRetryRunnerV2(llm, limiter=shared, max_concurrency=5)

def service(prompts):
    runner = make_runner()
    return runner.batch(prompts)

async def async_service(prompts):
    runner = make_runner()
    return await runner.abatch(prompts)


@router.post("/summary")
def summary(prompts: list[str]):
    return service(prompts)

@router.post("/async-summary")
async def async_summary(prompts: list[str]):
    return await async_service(prompts)
```

`def` 경로에서 연결 감시가 등록되어 있고 모델이 ainvoke를 지원하면 AnyIO 작업 스레드에서 서버 루프로 비동기 실행을 요청합니다. 중간 함수는 동기 형태를 유지합니다. `async def`에서는 직접 `await runner.abatch(prompts)`를 호출합니다. 연결 감시가 없는 일반 스크립트의 `batch`는 동기 경로를 사용합니다.

## 실제 vLLM으로 전환

`.env.example`을 `.env`로 복사한 다음 다음 값을 서버에 맞게 수정하세요. 주소는 컨테이너 기준이며 Docker 호스트에서 실행하는 vLLM의 기본 예시는 다음과 같습니다.

```dotenv
MODEL_BACKEND=vllm
VLLM_BASE_URL=http://host.docker.internal:8000/v1
VLLM_MODEL=your-served-model-name
VLLM_API_KEY=EMPTY
```

인증을 사용한다면 실제 키를 로컬 .env에 설정하고 공유하지 마세요. vLLM은 별도로 실행되어 있어야 합니다. 변경 후 `docker compose up -d --build --wait`로 반영합니다. 실제 서버에서는 모의 제어 문자열도 일반 프롬프트로 전달됩니다.

## 제한과 로그

- 기본값은 청크 10건, 배치당 최대 5건, 공용 모델 호출 100건입니다. 한 프로세스에서 같은 제한 객체를 공유하는 호출에 적용합니다. 서버는 워커 하나로 실행됩니다.
- 개별 재시도 2회, 실패 항목 재처리 1회이므로 모델 자체 재시도가 없을 때 입력 하나당 최대 6회 호출합니다. 비재시도 오류는 제외합니다.
- 60초는 실제 모델 통신 설정입니다. 실행 자리 대기와 전체 배치에는 별도 마감 시간이 없습니다. 모의 모델의 오류는 테스트용으로 직접 발생시킵니다.
- 연결 종료 감시는 일반 JSON 요청에서만 쓰세요. 본문 전체를 캐시하며 스트리밍이나 다른 수신 감시자와 함께 쓰지 않습니다. 외부 모델의 생성 중지까지 보장하지 않습니다.
- 로컬 개발용으로 127.0.0.1에만 공개합니다. 인증, 대기열 상한, 영속 저장은 포함하지 않습니다. 실제 요청의 오류 로그에는 모델 제공자가 보낸 내용이 포함될 수 있습니다.
- `docker compose logs -f api`에서 batch_id, request_id, 대기 시간과 최종 실패를 확인하세요. 코드 수정 후 다시 빌드하고, 종료할 때 `docker compose down`을 실행합니다.

## 함수 안에서 생성해도 공유되는 호출 한도

`src/demo/api.py`의 `process_groups`는 한 서비스에서 여러 `async_service`를 동시에 실행합니다. 각 함수가 `make_runner()`를 호출해도 모델과 리미터는 프로세스에서 하나씩 사용합니다. `llm.invoke()`처럼 모델을 직접 호출하는 경로에는 이 제한이 적용되지 않습니다.

| 모의 부하 시험 | 최대 동시 호출 | 완료 |
| --- | ---: | ---: |
| 한 서비스에서 25개 배치 × 20건, 배치당 5개, 공유 한도 100 | 100 | 500 |
| API 100개 × 5건, 요청마다 별도 한도 100 | 500 | 500 |
| API 100개 × 5건, 공유 한도 100 | 100 | 500 |

첫 번째 실험은 `tests/test_runner.py`의 `test_one_service_many_batches_uses_one_limit`에서, 나머지는 `docs/load_probe.py`에서 검증합니다. 동시 호출 한도는 누적 건수나 분당 호출 한도와 다릅니다.
