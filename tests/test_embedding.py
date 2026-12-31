"""
文件说明：Embedding 提供者单元测试（离线 Hash 实现 + OpenAI 兼容实现的 Mock 测试）。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.exceptions import ExternalServiceError
from app.services.embedding import HashEmbedding, OpenAICompatibleEmbedding
from tests.helpers import make_settings


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def test_hash_embedding_is_deterministic_normalized_and_fixed_dim() -> None:
    embedding = HashEmbedding(dim=64)
    vector = embedding.embed_query("Milvus 向量数据库与 RAG 检索")
    assert embedding.dim == 64
    assert len(vector) == 64
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-5)
    # 同样输入多次调用必须完全一致（blake2b 特征哈希，不依赖 Python 内置 hash 的随机盐）
    assert embedding.embed_query("Milvus 向量数据库与 RAG 检索") == vector
    assert embedding.embed_documents(["Milvus 向量数据库与 RAG 检索"])[0] == vector


def test_hash_embedding_prefers_related_text() -> None:
    embedding = HashEmbedding(dim=128)
    query = embedding.embed_query("Milvus 向量检索与索引")
    related = embedding.embed_query("Milvus 支持向量检索，并可以创建 HNSW 索引。")
    unrelated = embedding.embed_query("FastAPI 是一个 Python Web 框架。")
    assert _cosine(query, related) > _cosine(query, unrelated)


def test_hash_embedding_empty_text_returns_zero_vector() -> None:
    vector = HashEmbedding(dim=16).embed_query("!!!")
    assert len(vector) == 16
    assert all(value == 0.0 for value in vector)


def _mock_openai_embedding(monkeypatch: pytest.MonkeyPatch, handler: Any, **overrides: Any) -> OpenAICompatibleEmbedding:
    settings = make_settings(
        Path("/tmp/unused-embedding.db"),
        embedding_provider="openai_compatible",
        embedding_dim=8,
        embedding_model="mock-embedding",
        embedding_api_base="http://mock.local/v1/",
        embedding_api_key="test-key",
        embedding_batch_size=2,
        **overrides,
    )
    embedding = OpenAICompatibleEmbedding(settings)
    # 用 MockTransport 替换真实 HTTP 客户端，测试不访问外网
    monkeypatch.setattr(embedding, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    return embedding


def test_openai_compatible_embedding_batches_and_sends_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        requests.append(payload)
        template = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index), *template]}
                    for index in range(len(payload["input"]))
                ]
            },
        )

    embedding = _mock_openai_embedding(monkeypatch, handler)
    vectors = embedding.embed_documents(["a", "b", "c"])

    assert len(vectors) == 3
    assert len(requests) == 2  # batch_size=2，因此 3 条输入分 2 次请求
    assert requests[0]["input"] == ["a", "b"]
    assert requests[1]["input"] == ["c"]
    assert requests[0]["model"] == "mock-embedding"
    assert "dimensions" not in requests[0]
    assert embedding.embed_query("single") == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def test_openai_compatible_embedding_sends_dimensions_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 8}]})

    embedding = _mock_openai_embedding(monkeypatch, handler, embedding_send_dimensions=True)
    embedding.embed_query("hello")
    assert captured["dimensions"] == 8


def test_openai_compatible_embedding_rejects_dimension_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

    embedding = _mock_openai_embedding(monkeypatch, handler)
    with pytest.raises(ExternalServiceError) as exc_info:
        embedding.embed_query("hello")
    assert exc_info.value.code == "embedding_dim_mismatch"


def test_openai_compatible_embedding_maps_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    embedding = _mock_openai_embedding(monkeypatch, handler)
    with pytest.raises(ExternalServiceError) as exc_info:
        embedding.embed_query("hello")
    assert exc_info.value.code == "embedding_error"
    assert "HTTP 500" in exc_info.value.message
