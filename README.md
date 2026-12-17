# FastAPI 동기·비동기 LLM 배치 예제

Docker Compose로 API 서버 한 개를 실행합니다. 기본값은 외부 API 요청이나 GPU가 필요 없는 모의 모델입니다. Docker Desktop의 Linux 컨테이너 환경에서 프로젝트 폴더로 이동해 실행하세요.

[연결 종료 실험과 적용 가이드 열기](https://sungreong.github.io/llm-batch-runner/) · 브라우저에서 배치 취소와 동시 호출 한도를 비교할 수 있습니다.

## 빠른 실행

```powershell
docker compose up -d --build --wait
docker compose exec -T api python -m demo.client
docker compose exec -T api python -m demo.script
docker compose exec -T api python -m unittest discover -s tests -v
```

- [Swagger UI](http://127.0.0.1:18080/docs)에서 배치 엔드포인트를 호출할 수 있습니다.
- [상태 조회](http://127.0.0.1:18080/health)는 프로세스와 설정을 확인합니다. 모델 연결은 실제 배치 요청으로 확인하세요.
- `demo.client`는 기본 모의 설정에서 일부 실패와 혼합 경로를 포함한 연결 취소를 재현합니다. 의도적으로 오류 로그가 출력됩니다.
- `demo.script`는 API 서버를 거치지 않고 별도 프로세스에서 동기·비동기 모델 호출을 실행합니다. vLLM 설정 시 실제 모델을 호출합니다.

## 라우터가 여러 개라면 어디에 등록할까?

[앱과 상위 라우터](src/demo/api.py), [각 경로와 서비스](src/demo/routes.py), [DB와 모델 처리](src/demo/mixed.py)를 분리했습니다. 아래 세 가지 중 기존 구조에 맞는 **한 가지**를 선택합니다.

| 기존 구조 | 등록 위치 |
| --- | --- |
| 여러 JSON 라우터에서 배치 실행 | 아래처럼 공통 상위 라우터에 한 번 적용합니다. |
| 기존 라우터 하나만 배치 실행 | `app.include_router(batch_router, dependencies=[disconnect_dependency()])`로 처음 등록합니다. |
| 같은 라우터의 특정 API만 실행 | `@router.post("/summary", dependencies=[disconnect_dependency()])`에만 붙입니다. |

```python
from fastapi import APIRouter
from demo import nested_routes, routes
from llm_runner.fastapi_batch import disconnect_dependency

jobs = APIRouter(dependencies=[disconnect_dependency()])
jobs.include_router(routes.batch_router)  # /batch, /abatch
jobs.include_router(routes.mixed_router)  # /mixed
jobs.include_router(nested_routes.router)
app.include_router(jobs)
app.include_router(routes.health_router)  # /health는 감시 제외
```

하위 경로를 먼저 구성한 뒤 앱에 포함합니다. 이미 등록한 경로를 다시 추가하면 기존 경로가 먼저 요청을 받을 수 있습니다. 감시 작업이 본문을 캐시하고 ASGI 메시지를 읽으므로 업로드·스트리밍 경로나 따로 `request.receive()`를 읽는 코드와 함께 쓰지 않습니다.

**기존 서비스에서 lifespan으로 등록한다면** [api.py](src/demo/api.py)의 `lifespan_app`처럼 `yield` 앞에서 `register_routes(application)`을 한 번 호출합니다. Compose 기본 앱은 생성 시 등록합니다. 두 방식은 같은 등록 함수를 사용합니다. 다음 명령은 별도 포트에서 lifespan 예제를 실행합니다.

```powershell
docker compose run --rm -p 127.0.0.1:18081:8000 api python -m uvicorn demo.api:lifespan_app --host 0.0.0.0 --port 8000
```

### 내 서비스에 맞는 호출 방식 고르기

[![비동기 라우터에서 동기 서비스, 비동기 서비스, 동기 안의 비동기 서비스를 호출하는 세 경로](docs/images/24-call-paths.svg)](docs/images/24-call-paths.svg)

동기 서비스를 유지하려면 첫 번째 경로를, 처음부터 비동기로 호출할 수 있다면 두 번째 경로를 선택하세요. 세 번째는 동기 함수가 내부에서 비동기 결과를 받아야 할 때 사용합니다.

| 호출하는 함수 | 실행 방법 |
| --- | --- |
| FastAPI `def` → 동기 함수 여러 단계 | 서비스에서 `make_runner().batch(prompts)`를 호출합니다. FastAPI가 라우터를 작업 스레드에서 실행합니다. |
| `async def` → 비동기 모델 | `await make_runner().abatch(prompts)`를 호출합니다. |
| `async def` → 기존 동기 함수 안에서 배치 | 오래 걸리는 동기 함수만 `await run_in_threadpool(func, rows, strip=True)`로 실행합니다. DB 세션은 원래 실행 문맥에 둡니다. |
| 동기 서비스 → 비동기 함수 | [POST /nested](src/demo/nested_routes.py) 예제처럼 AnyIO 작업 스레드에서 `anyio.from_thread.run`으로 결과를 받습니다. |
| 스크립트 | HTTP 감시 없이 실행합니다. HTTP 클라이언트 스크립트의 Ctrl+C는 서버가 연결 종료를 받아야 감지됩니다. |

### 버전별 설정과 확인

| 패키지 | Compose 기본 | 별도 검증 조합 |
| --- | --- | --- |
| FastAPI | 0.116.1 | 0.136.3 |
| langchain | 1.1.3 | 1.1.3 |
| langchain-core | 1.2.18 | 1.2.17 |
| langchain-openai | 1.1.9 | 1.1.10 |
| openai | 1.109.1 | 2.54.0 |

- **FastAPI 0.116.1**에서는 `scope` 인자를 지원하지 않습니다. `disconnect_dependency()`는 `Depends(stop_on_disconnect)`를 반환합니다.
- **0.118.0~0.120.x**에서는 기본 정리 시점이 응답 이후이고 함수 범위를 선택할 수 없습니다. 이 구간은 미검증입니다. 응답이 시작된 뒤 499 처리가 충돌할 수 있어 위 검증 조합 중 하나를 권장합니다.
- **0.121.0 이상**에서는 헬퍼가 `scope="function"` 지원 여부를 확인해 응답 전 감시를 종료합니다. [FastAPI의 버전별 정리 시점](https://fastapi.tiangolo.com/advanced/advanced-dependencies/)
- **LangChain**은 버전 번호로 호출 방식을 선택하지 않습니다. 실행기는 모델의 `ainvoke`를 사용합니다. 동기 전용 모델은 `batch`에서 실행 중인 호출이 타임아웃까지 남을 수 있습니다. `ainvoke`가 내부적으로 동기 함수를 스레드에 위임하는 경우도 같습니다. 비동기 경로는 실제 비동기 I/O를 지원하는 모델로 검증하세요. [LangChain Runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)
- 버전을 변경할 때는 위 네 Python 패키지의 의존성을 함께 확인합니다. 특히 두 번째 조합은 OpenAI SDK 2.x로 검증했습니다. 기본 조합을 유지하려면 `requirements.txt` 전체를 사용합니다.

```powershell
docker compose up -d --build --wait
docker compose exec -T api python -m pip check
docker compose exec -T api python -m unittest discover -s tests
Get-Content -Raw docs/reproduce.py | docker compose exec -T api python -
```

마지막 명령은 실제 로컬 Uvicorn과 모의 모델 전송을 사용합니다. 8건 중 2건을 시작한 시점에 연결을 끊으면 같은 실행기로도 감시가 없는 `/no-watch`는 6건을 더 보내고, 감시가 있는 `/wrapped`는 0건을 더 보냅니다. 운영 환경에서는 `docker compose logs -f api`로 `클라이언트 연결 종료`와 `배치 중단`을 확인합니다. 전자가 없다면 먼저 프록시를 거치지 않고 직접 호출해 보고, 이벤트 루프를 막는 동기 작업과 라우터 등록 위치를 확인합니다. 이미 전송된 추론이 모델 서버에서도 중단되는지는 별도 확인이 필요합니다.

항목 ID 기본값은 `batch-<UUID>`입니다. 서비스별 구분이 필요하면 실행기 생성 시 `request_id_prefix="summary-"`처럼 지정합니다.

## 비동기 API가 동기 서비스와 DB를 함께 호출할 때

FastAPI 0.116.1, LangChain 1.1.3, langchain-core 1.2.18, langchain-openai 1.1.9, OpenAI SDK 1.109.1을 사용합니다. 예제는 상위 라우터에서 `disconnect_dependency()`를 한 번 등록합니다.

동기 서비스가 끝날 때까지 이벤트 루프가 막히면 연결 종료를 기다리는 감시 작업도 늦어집니다. 기존 동기 함수의 호출 순서를 유지하려면 비동기 라우터에서 처음 동기 서비스로 진입하는 곳에 `await run_in_threadpool(service, rows, strip=True)`를 씁니다. 동기와 비동기 중 실행할 함수를 고르는 예제는 [mixed.py](src/demo/mixed.py)에 있습니다.

| POST 경로 | DB 조회 이후 모델을 호출하는 과정 |
| --- | --- |
| `/mixed?mode=sync` | `execute`가 동기 서비스를 AnyIO 작업 스레드로 보냅니다. pandas 전처리와 중첩된 `run_model()`이 이어지고 `runner.batch()`가 모델을 호출합니다. |
| `/mixed?mode=async` | `execute`가 비동기 서비스를 기다립니다. pandas만 작업 스레드에서 처리하고 `await runner.abatch()`를 실행합니다. |
| `/mixed?mode=nested` | 기존 동기 함수 `process_v1`에서 비동기 함수 `process_v1_v1`의 결과가 필요합니다. AnyIO 작업 스레드에서 이벤트 루프로 돌아가 `await runner.abatch()`를 실행합니다. |

### 기존 동기 비즈니스 로직을 유지해야 하는 경우

[전용 라우터](src/demo/nested_routes.py)에서 `POST /nested`를 호출하면 `/mixed?mode=nested`와 같은 처리 경로를 실행합니다. [상위 라우터](src/demo/api.py)에서 연결 감시를 한 번 등록합니다.

```powershell
$body = @{prompts = @("A", "[recover]", "[fail]")} | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:18080/nested" -Method Post -ContentType "application/json" -Body $body
```

여러 서비스가 동기 함수 `process_v1`을 함께 쓰고 있어 이를 `async def`로 바꾸면 호출부까지 모두 수정해야 한다고 가정합니다. 이때 안쪽의 LLM 함수만 비동기로 호출해야 한다면 `mode=nested`를 선택하세요.

`process_v1`의 동기 선언과 pandas 전처리는 유지합니다. 바꾸는 곳은 두 군데입니다. 바깥의 `process`에서 `run_in_threadpool`로 진입하고, 안쪽의 `process_v1`에서 `anyio.from_thread.run`으로 비동기 결과를 받습니다. 같은 호출 경로를 쓰는 다른 진입점도 AnyIO 작업 스레드에서 실행되는지 확인하세요.

`async process → def process_v1 → async process_v1_v1` 구조입니다. [브라우저에서 중첩 호출 예제 열기](https://sungreong.github.io/llm-batch-runner/#nested)

[![process에서 작업 스레드의 process_v1으로 진입한 뒤 process_v1_v1을 원래 이벤트 루프에서 실행하는 순서](docs/images/25-nested.svg)](docs/images/25-nested.svg)

동기 함수는 작업 스레드에서 결과를 기다립니다. 그동안 이벤트 루프는 모델 응답과 클라이언트 연결 종료를 처리할 수 있습니다.

아래 코드는 [실행 예제](src/demo/mixed.py)의 중첩 호출 부분입니다.

```python
from functools import partial

import anyio
from starlette.concurrency import run_in_threadpool

from demo.mixed import prepare_prompts
from demo.settings import make_runner
from llm_runner.runner_runtime import check_disconnect


async def process(rows, *, strip=True):
    return await run_in_threadpool(process_v1, rows, strip=strip)


def process_v1(rows, *, strip):
    prompts = prepare_prompts(rows, strip=strip)
    check_disconnect()
    return anyio.from_thread.run(partial(process_v1_v1, prompts=prompts))


async def process_v1_v1(*, prompts):
    check_disconnect()
    return await make_runner().abatch(prompts)
```

1. `process`가 `run_in_threadpool`로 동기 함수를 AnyIO 작업 스레드에 맡깁니다. 그동안 이벤트 루프는 연결 종료를 감시할 수 있습니다.
2. `process_v1`은 pandas 처리를 마친 뒤 `anyio.from_thread.run`으로 비동기 함수를 원래 이벤트 루프에 예약하고 결과를 기다립니다. `partial`은 키워드 인자 `prompts`를 전달합니다.
3. `process_v1_v1`이 `abatch`를 기다립니다. 완료되면 결과가 동기 함수로 돌아가고, 이어서 `process`가 결과를 받습니다.

**더 단순하게 처리할 수 있는 경우**  동기 함수에서 `runner.batch()`만 쓴다면 직접 전환할 필요가 없습니다. 호출 경로가 모두 비동기라면 `await`로 연결하세요.

**AnyIO worker thread 오류가 뜬다면** `process`에서 `process_v1(rows, strip=True)`를 직접 호출했는지 확인하세요. 이 예제처럼 별도 토큰 없이 `anyio.from_thread.run`을 쓰려면 AnyIO 작업 스레드에서 호출해야 합니다. `asyncio.to_thread`나 일반 스레드 풀로는 이 조건을 충족하지 못합니다.

### A가 연결을 끊으면 대기하던 B는 어떻게 될까요?

[![공유 한도 2건에서 요청 A의 연결을 끊으면 남은 6건을 전송하지 않고 요청 B의 2건이 완료되는 실험](docs/images/26-disconnect.svg)](docs/images/26-disconnect.svg)

모의 모델로 측정한 결과입니다. 이미 전송한 요청의 추론이 실제 모델 서버에서도 중단되는지는 별도로 확인해야 합니다.

[연결 종료 테스트](tests/test_nested_async.py)는 공유 한도 2개를 요청 A가 사용 중일 때 요청 B를 시작합니다. A의 연결을 끊으면 진행 중인 모의 호출 2건이 취소되고, 남은 6건은 전송되지 않으며 B는 두 건 모두 완료됩니다.

```powershell
docker compose up -d --build --wait
docker compose exec -T api python tests/test_nested_async.py
```

### 세 가지 모드 실행하기

라우터는 요청마다 임시 SQLite DB를 만들고 aiosqlite로 조회합니다. 작업 스레드에는 조회를 마친 값만 전달합니다. 모델 응답이 오면 성공 항목을 원래 위치에 저장하고 다시 조회해 반환합니다. 처리 함수가 종료되면 임시 DB가 닫힙니다.

연결 종료가 감지되면 다음 모델 호출을 막고, 저장과 커밋 직전에도 취소 상태를 확인합니다. 이미 실행 중인 동기 pandas 작업은 끝까지 진행할 수 있고 이미 끝난 커밋은 취소할 수 없습니다.

```powershell
$body = @{prompts = @("  A  ", "[recover]", "[fail]", "D")} | ConvertTo-Json
foreach ($mode in "sync", "async", "nested") {
    Invoke-RestMethod -Uri "http://127.0.0.1:18080/mixed?mode=$mode" -Method Post -ContentType "application/json" -Body $body
}
```

기본 모의 모델에서는 세 모드 모두 A의 공백을 제거하고 `[recover]`를 복구합니다. `[fail]`만 남아 `status=partial_failure`와 `failed_indices=[2]`가 돌아옵니다. 연결 종료는 `docker compose exec -T api python -m demo.client`로 재현할 수 있습니다.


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
| [api.py](src/demo/api.py) | 상위 라우터와 lifespan 등록 |
| [routes.py](src/demo/routes.py) | 동기·비동기 엔드포인트와 부분 실패 처리 |
| [settings.py](src/demo/settings.py) | 모델과 CallLimiter 공유, 함수 호출마다 Runner 생성 |
| [client.py](src/demo/client.py) | 실제 HTTP 연결 종료 및 다른 요청의 정상 처리 확인 |
| [script.py](src/demo/script.py) | 일반 스크립트 예시 |
| [test_runner.py](tests/test_runner.py) | 단위 테스트 및 API 테스트 |

기존 프로젝트에는 `src/llm_runner` 폴더를 가져오고 상위 `src`를 Python 모듈 경로로 사용합니다. 기존 단일 파일과 분리본의 ContextVar는 서로 다릅니다. Runner와 의존성은 반드시 같은 분리본에서 가져오세요.

```python
from fastapi import APIRouter
from llm_runner.runner_core import LangChainRetryRunnerV2, BatchExecutionError
from llm_runner.runner_runtime import CallLimiter
from llm_runner.fastapi_batch import disconnect_dependency

router = APIRouter(dependencies=[disconnect_dependency()])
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

`src/demo/routes.py`의 `process_groups`는 한 서비스에서 여러 `async_service`를 동시에 실행합니다. 각 함수가 `make_runner()`를 호출해도 모델과 리미터는 프로세스에서 하나씩 사용합니다. `llm.invoke()`처럼 모델을 직접 호출하는 경로에는 이 제한이 적용되지 않습니다.

| 모의 부하 시험 | 최대 동시 호출 | 완료 |
| --- | ---: | ---: |
| 한 서비스에서 25개 배치 × 20건, 배치당 5개, 공유 한도 100 | 100 | 500 |
| API 100개 × 5건, 요청마다 별도 한도 100 | 500 | 500 |
| API 100개 × 5건, 공유 한도 100 | 100 | 500 |

첫 번째 실험은 `tests/test_runner.py`의 `test_one_service_many_batches_uses_one_limit`에서, 나머지는 `docs/load_probe.py`에서 검증합니다. 동시 호출 한도는 누적 건수나 분당 호출 한도와 다릅니다.
