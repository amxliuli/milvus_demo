"""
文件说明：HTTP 请求上下文中间件：生成 request_id、记录访问日志与耗时、写入响应头。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

import time
import uuid

from fastapi import Request
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response


class RequestContextMiddleware(BaseHTTPMiddleware):
    """为每个请求绑定 request_id，并输出一条包含状态码与耗时的访问日志。"""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()

        # contextualize 会让当前协程内所有 logger 调用自动带上 extra["request_id"]
        with logger.contextualize(request_id=request_id):
            logger.info("--> {} {} query={}", request.method, request.url.path, request.url.query or "-")
            try:
                response = await call_next(request)
            except Exception:
                elapsed_ms = (time.perf_counter() - start) * 1000
                logger.exception("!!! {} {} 未处理异常 ({:.1f} ms)", request.method, request.url.path, elapsed_ms)
                raise

            elapsed_ms = (time.perf_counter() - start) * 1000
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
            logger.info(
                "<-- {} {} -> {} ({:.1f} ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
