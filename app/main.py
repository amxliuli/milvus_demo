"""
文件说明：FastAPI 应用入口：应用工厂、lifespan 资源管理、全局异常处理、路由注册。
时间：2026-12-31
作者：amx
版本：0.1.0

启动方式：
    uv run uvicorn app.main:app --reload
接口文档：
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import platform
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import grpc
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pymilvus import MilvusException
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.core.middleware import RequestContextMiddleware
from app.services.embedding import build_embedding_provider
from app.services.llm import LLMService
from app.services.milvus_service import MilvusService, translate_milvus_error
from app.services.rag_service import RagService

APP_DESCRIPTION = """
基于 **FastAPI + loguru + Milvus（pymilvus）+ uv + Python 3.12** 的 Milvus 学习与 RAG 入门 Demo。

### 推荐学习顺序
1. `GET /api/v1/milvus/info` 了解运行模式与能力边界（默认 Milvus Lite，无需 Docker）；
2. `POST /api/v1/rag/documents/seed` 一键导入 7 篇示例文档；
3. 按 `GET /api/v1/learning/roadmap` 的 10 个模块依次调用接口；
4. 在 `POST /api/v1/rag/ask` 体验 dense / bm25 / hybrid 三种召回，未配置 LLM 时自动降级为检索摘要；
5. 需要分区、别名、HNSW 等完整能力时，执行 `docker compose up -d` 并切换 `MILVUS_URI`。

### 统一错误结构
```json
{"error": {"code": "milvus_error", "message": "错误说明", "details": null}}
```
"""


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details}},
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """把业务异常、参数校验异常、Milvus 异常与未知异常统一转换为一致的 JSON 结构。"""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        log = logger.error if exc.status_code >= 500 else logger.warning
        log("业务异常 {} {} -> {} [{}] {}", request.method, request.url.path, exc.status_code, exc.code, exc.message)
        return _error_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # 仅保留可 JSON 序列化的字段，避免 pydantic 的 ctx.error(ValueError) 导致序列化失败
        details = [
            {
                "loc": ".".join(str(part) for part in error.get("loc", [])),
                "msg": error.get("msg", ""),
                "type": error.get("type", ""),
            }
            for error in exc.errors()
        ]
        logger.warning("参数校验失败 {} {} -> 422 详情={}", request.method, request.url.path, details)
        return _error_response(422, "validation_error", "请求参数校验失败", details)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(exc.status_code, "http_error", str(exc.detail), headers=exc.headers)

    @app.exception_handler(MilvusException)
    async def handle_milvus_error(request: Request, exc: MilvusException) -> JSONResponse:
        # 兜底：正常情况下服务层已把异常翻译为 AppError
        app_error = translate_milvus_error(exc, "Milvus 操作")
        logger.warning("Milvus 异常 {} {}: {}", request.method, request.url.path, app_error.message)
        return _error_response(app_error.status_code, app_error.code, app_error.message, app_error.details)

    @app.exception_handler(grpc.RpcError)
    async def handle_grpc_error(request: Request, exc: grpc.RpcError) -> JSONResponse:
        app_error = translate_milvus_error(exc, "Milvus RPC 调用")
        logger.warning("gRPC 异常 {} {}: {}", request.method, request.url.path, app_error.message)
        return _error_response(app_error.status_code, app_error.code, app_error.message, app_error.details)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未处理异常 {} {}: {}", request.method, request.url.path, exc)
        return _error_response(500, "internal_error", "服务器内部错误，请查看服务端日志")


def create_app(settings: Settings | None = None) -> FastAPI:
    """应用工厂：测试时可传入自定义 Settings（临时数据库、关闭文件日志等）。"""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(app_settings)
        app_settings.ensure_local_dirs()
        logger.info("=" * 72)
        logger.info(
            "启动 {} v{} | Python {} | mode={} | uri={}",
            app_settings.app_name,
            app_settings.app_version,
            platform.python_version(),
            app_settings.milvus_mode,
            app_settings.safe_milvus_uri,
        )

        embedding = build_embedding_provider(app_settings)
        milvus: MilvusService | None = None
        try:
            milvus = MilvusService(app_settings, embedding)
            if app_settings.auto_create_collection:
                created = milvus.ensure_collection(app_settings.collection_name)
                logger.info(
                    "默认集合 {} {}",
                    app_settings.collection_name,
                    "不存在，已自动创建" if created else "已存在",
                )
        except Exception:
            if milvus is not None:
                milvus.close()
            embedding.close()
            raise

        llm = LLMService(app_settings)
        rag = RagService(app_settings, milvus, embedding, llm)
        app.state.embedding = embedding
        app.state.milvus = milvus
        app.state.rag = rag

        logger.info(
            "服务就绪 Swagger=/docs embedding={}({}) dim={} llm={}",
            embedding.name,
            embedding.model,
            embedding.dim,
            "已配置" if app_settings.llm_configured else "未配置（RAG 将降级为检索摘要）",
        )
        try:
            yield
        finally:
            rag.close()
            embedding.close()
            milvus.close()
            logger.info("应用已关闭")

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=APP_DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.settings = app_settings

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(api_router, prefix="/api/v1")

    @app.get("/", tags=["系统"], summary="应用入口与快速开始")
    def root() -> dict[str, Any]:
        return {
            "name": app_settings.app_name,
            "version": app_settings.app_version,
            "description": "FastAPI + loguru + Milvus 学习与 RAG 入门 Demo（作者：amx）",
            "docs": "/docs",
            "redoc": "/redoc",
            "quickstart": [
                "GET /api/v1/milvus/info 查看运行模式与能力",
                "POST /api/v1/rag/documents/seed 导入示例文档",
                "GET /api/v1/learning/roadmap 查看 10 个学习模块",
                "POST /api/v1/rag/ask 体验 RAG 问答",
            ],
            "module_10_matrices": {
                "mode": app_settings.milvus_mode,
                "collection": app_settings.collection_name,
                "embedding": app_settings.embedding_provider,
                "embedding_dim": app_settings.embedding_dim,
                "llm_configured": app_settings.llm_configured,
            },
        }

    return app


app = create_app()
