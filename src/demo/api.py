"""Compose uses app. Use lifespan_app for startup-time registration instead."""

from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from llm_runner.fastapi_batch import disconnect_dependency

from . import nested_routes, routes
from .routes import process_groups as process_groups
from .settings import configure_logging

configure_logging()


def register_routes(app: FastAPI):
    # 동일 앱의 lifespan이 여러 번 시작돼도 경로를 중복 등록하지 않는다.
    if getattr(app.state, "routes_registered", False):
        return
    # 일반 JSON 배치 경로만 묶고 상위 라우터에서 감시를 한 번 적용한다.
    jobs = APIRouter(dependencies=[disconnect_dependency()])
    jobs.include_router(routes.batch_router)
    jobs.include_router(routes.mixed_router)
    jobs.include_router(nested_routes.router)
    app.include_router(jobs)
    app.include_router(routes.health_router)
    app.state.routes_registered = True
    app.openapi_schema = None


# 사례 1. 앱 생성 시 등록한다. Compose의 기본 진입점이다.
app = FastAPI(title="LLM Runner · Batch API")
register_routes(app)


# 사례 2. 기존 서비스에서 시작 시 라우터를 등록한다면 yield 전에 호출한다.
@asynccontextmanager
async def lifespan(application: FastAPI):
    register_routes(application)
    yield


lifespan_app = FastAPI(title="LLM Runner · Lifespan API", lifespan=lifespan)
