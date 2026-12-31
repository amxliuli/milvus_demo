"""
文件说明：LLM 调用失败时 RAG 降级行为的测试（使用不可达地址，避免依赖真实 LLM）。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.rag_service import RagService
from tests.helpers import make_settings


def test_llm_failure_degrades_to_retrieval_summary(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path / "llm_fallback.db",
        llm_api_key="dummy-key",
        llm_api_base="http://127.0.0.1:9/v1",  # 9 号端口通常无服务，连接会被快速拒绝
        llm_model="unreachable-model",
        llm_timeout=0.5,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        ingested = client.post(
            "/api/v1/rag/documents",
            json={
                "doc_id": "llm-doc",
                "content": "Milvus 支持混合检索，RRFRanker 用于融合排序，WeightedRanker 用于加权融合。",
                "category": "milvus",
            },
        )
        assert ingested.status_code == 201

        response = client.post(
            "/api/v1/rag/ask",
            json={"question": "Milvus 混合检索用什么融合排序器？", "top_k": 2, "mode": "hybrid"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["answer_source"] == "retrieval_only"
        assert body["model"] is None
        assert body["usage"] is None
        assert body["warning"] and "LLM 调用失败" in body["warning"]
        assert "retrieval_only" in body["answer"]
        assert body["contexts"]
        assert "RRFRanker" in body["contexts"][0]["text"]


def test_score_threshold_semantics_for_l2_and_similarity() -> None:
    # 相似度类分数越大越好；L2 距离越小越好
    assert RagService._passes_threshold(0.42, "cosine", 0.4) is True
    assert RagService._passes_threshold(0.31, "cosine", 0.4) is False
    assert RagService._passes_threshold(3.0, "bm25", 2.0) is True
    assert RagService._passes_threshold(0.8, "bM25".lower(), 2.0) is False
    assert RagService._passes_threshold(0.5, "l2", 1.0) is True
    assert RagService._passes_threshold(1.5, "l2", 1.0) is False
