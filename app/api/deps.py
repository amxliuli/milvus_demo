"""
文件说明：FastAPI 依赖注入：从 app.state 获取配置单例与各服务实例。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.services.embedding import EmbeddingProvider
from app.services.milvus_service import MilvusService
from app.services.rag_service import RagService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_milvus(request: Request) -> MilvusService:
    return request.app.state.milvus


def get_embedding(request: Request) -> EmbeddingProvider:
    return request.app.state.embedding


def get_rag(request: Request) -> RagService:
    return request.app.state.rag


def resolve_collection_name(collection_name: str | None, settings: Settings) -> str:
    """请求未显式传集合名时使用配置中的默认集合。"""
    return (collection_name or settings.collection_name).strip()


SettingsDep = Annotated[Settings, Depends(get_settings)]
MilvusDep = Annotated[MilvusService, Depends(get_milvus)]
EmbeddingDep = Annotated[EmbeddingProvider, Depends(get_embedding)]
RagDep = Annotated[RagService, Depends(get_rag)]
