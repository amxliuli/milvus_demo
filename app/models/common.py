"""
文件说明：通用响应模型（统一错误结构）。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorInfo(BaseModel):
    code: str = Field(description="机器可读错误码，例如 milvus_error / collection_not_found")
    message: str = Field(description="面向调用方的错误说明")
    details: Any | None = Field(default=None, description="可选的结构化错误详情")


class ErrorResponse(BaseModel):
    error: ErrorInfo
