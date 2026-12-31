"""
文件说明：业务异常体系。所有异常最终由全局异常处理器转换为统一的 JSON 错误结构。
时间：2026-12-31
作者：amx
版本：0.1.0

错误响应格式：
{
  "error": {
    "code": "milvus_error",
    "message": "面向调用方的错误说明",
    "details": null
  }
}
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """业务异常基类：携带 HTTP 状态码、机器可读错误码与可选详情。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "app_error",
        status_code: int = 400,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class BadRequestError(AppError):
    """请求参数或业务规则不满足。"""

    def __init__(self, message: str, *, code: str = "bad_request", details: Any | None = None) -> None:
        super().__init__(message, code=code, status_code=400, details=details)


class NotFoundError(AppError):
    """资源不存在。"""

    def __init__(self, message: str, *, code: str = "not_found", details: Any | None = None) -> None:
        super().__init__(message, code=code, status_code=404, details=details)


class ConflictError(AppError):
    """资源冲突，例如重复创建集合。"""

    def __init__(self, message: str, *, code: str = "conflict", details: Any | None = None) -> None:
        super().__init__(message, code=code, status_code=409, details=details)


class FeatureNotSupportedError(AppError):
    """当前 Milvus 部署形态不支持该能力（例如 Milvus Lite 不支持分区与别名）。"""

    def __init__(self, message: str, *, code: str = "milvus_feature_not_supported", details: Any | None = None) -> None:
        super().__init__(message, code=code, status_code=501, details=details)


class ExternalServiceError(AppError):
    """外部依赖（Embedding 服务、LLM 服务）调用失败。"""

    def __init__(self, message: str, *, code: str = "external_service_error", status_code: int = 502, details: Any | None = None) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
