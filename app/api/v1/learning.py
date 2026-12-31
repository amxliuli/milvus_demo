"""
文件说明：学习指南路由：路线图、过滤表达式示例、curl 示例、练习题。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi import APIRouter

from app.services.learning_content import (
    CURL_EXAMPLES,
    EXERCISES,
    FILTER_EXAMPLES,
    LEARNING_ROADMAP,
)

router = APIRouter(prefix="/learning", tags=["学习指南"])


@router.get("/roadmap", summary="Milvus -> RAG 学习路线图（10 个模块 + 对应接口）")
def roadmap() -> dict:
    """建议按模块顺序，在 /docs 中逐个调用对应接口并观察响应。"""
    return {
        "total_modules": len(LEARNING_ROADMAP),
        "how_to_use": [
            "启动服务后打开 /docs（Swagger UI）",
            "调用 POST /api/v1/rag/documents/seed 导入示例文档",
            "按模块顺序调用 endpoints 中的接口，对照 knowledge_points 理解每个参数",
            "完成 /api/v1/learning/exercises 中的练习",
            "配置真实 Embedding 与 LLM 后，再体验一次完整 RAG",
        ],
        "modules": LEARNING_ROADMAP,
    }


@router.get("/filters", summary="标量过滤表达式示例（query / search / delete 通用）")
def filters() -> dict:
    return {"count": len(FILTER_EXAMPLES), "examples": FILTER_EXAMPLES}


@router.get("/examples", summary="curl 快速上手示例")
def examples() -> dict:
    return {"count": len(CURL_EXAMPLES), "examples": CURL_EXAMPLES}


@router.get("/exercises", summary="动手练习题")
def exercises() -> dict:
    return {"count": len(EXERCISES), "exercises": EXERCISES}
