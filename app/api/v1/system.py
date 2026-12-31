"""
文件说明：系统信息与健康检查路由。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import MilvusDep, SettingsDep

router = APIRouter(tags=["系统"])


@router.get("/health", summary="健康检查")
def health(settings: SettingsDep, milvus: MilvusDep) -> dict:
    """返回应用与 Milvus 的当前状态，可用于容器探活。"""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "milvus": milvus.health(),
        "embedding": {
            "provider": settings.embedding_provider,
            "model": settings.embedding_model_name,
            "dim": settings.embedding_dim,
        },
        "llm": {
            "configured": settings.llm_configured,
            "model": settings.llm_model,
        },
    }


@router.get("/milvus/info", summary="Milvus 运行模式与能力矩阵（学习起点）")
def milvus_info(milvus: MilvusDep) -> dict:
    """查看 Lite / Standalone 模式、版本、支持的索引类型与特性支持情况。"""
    return milvus.get_info()
