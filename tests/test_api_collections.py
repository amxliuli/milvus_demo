"""
文件说明：系统信息、集合生命周期、学习指南接口的端到端测试（基于 Milvus Lite）。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_health_info_and_default_collection(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    health_body = health.json()
    assert health_body["status"] == "ok"
    assert health_body["milvus"]["default_collection"] == "test_chunks"
    assert health_body["milvus"]["default_collection_exists"] is True
    assert health_body["milvus"]["default_collection_rows"] == 0
    assert health_body["embedding"] == {"provider": "hash", "model": "hash-bow-64", "dim": 64}
    assert health_body["llm"]["configured"] is False

    info = client.get("/api/v1/milvus/info").json()
    assert info["mode"] == "milvus_lite"
    assert info["milvus_lite"] is True
    assert info["embedding"]["dim"] == 64
    assert info["capabilities"]["hybrid_search"] == "supported"
    assert info["capabilities"]["partitions"] == "not_supported_on_lite"
    assert "AUTOINDEX" in info["supported_dense_index_types"]
    assert "HNSW" not in info["supported_dense_index_types"]

    collections = client.get("/api/v1/collections").json()
    assert collections == {"count": 1, "collections": ["test_chunks"]}

    desc = client.get("/api/v1/collections/test_chunks").json()
    assert desc["dimension"] == 64
    assert desc["bm25_enabled"] is True
    assert desc["load_state"] == "Loaded"
    assert desc["consistency_level"] == "Strong"
    assert desc["enable_dynamic_field"] is True
    field_names = {field["name"] for field in desc["fields"]}
    assert {"id", "text", "dense", "sparse", "meta", "tags", "doc_id", "chunk_index"}.issubset(field_names)
    # Milvus Lite 不回显 functions，但 sparse 字段存在即表示 BM25 已启用
    index_fields = {index["field_name"] for index in desc["indexes"]}
    assert index_fields == {"dense", "sparse"}


def test_create_and_drop_collection(client: TestClient) -> None:
    payload = {
        "name": "custom_a",
        "description": "自定义集合",
        "metric_type": "IP",
        "dense_index_type": "FLAT",
        "enable_bm25": False,
    }
    created = client.post("/api/v1/collections", json=payload)
    assert created.status_code == 201
    body = created.json()
    assert body["collection_name"] == "custom_a"
    assert body["bm25_enabled"] is False
    assert body["dimension"] == 64
    assert {field["name"] for field in body["fields"]}.isdisjoint({"sparse"})
    assert len(body["indexes"]) == 1
    assert body["indexes"][0]["field_name"] == "dense"
    assert body["indexes"][0]["metric_type"] == "IP"
    assert body["indexes"][0]["index_type"] == "FLAT"

    duplicate = client.post("/api/v1/collections", json={"name": "custom_a"})
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "collection_exists"

    invalid_name = client.post("/api/v1/collections", json={"name": "1-bad name"})
    assert invalid_name.status_code == 422
    assert invalid_name.json()["error"]["code"] == "validation_error"

    invalid_index = client.post(
        "/api/v1/collections",
        json={"name": "custom_b", "dense_index_type": "NOT_A_INDEX"},
    )
    assert invalid_index.status_code == 400
    assert invalid_index.json()["error"]["code"] == "bad_request"

    dropped = client.delete("/api/v1/collections/custom_a")
    assert dropped.status_code == 200
    assert dropped.json()["dropped"] is True

    missing = client.get("/api/v1/collections/custom_a")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "collection_not_found"


def test_learning_roadmap_matches_registered_routes(client: TestClient) -> None:
    roadmap = client.get("/api/v1/learning/roadmap").json()
    assert roadmap["total_modules"] == 10
    assert len(roadmap["modules"]) == 10
    for module in roadmap["modules"]:
        assert module["knowledge_points"]
        assert module["endpoints"]

    # 文档里列出的每个接口都必须在 OpenAPI 中真实存在，防止文档与路由漂移
    openapi_paths = client.app.openapi()["paths"]
    for module in roadmap["modules"]:
        for endpoint in module["endpoints"]:
            path = endpoint["path"]
            method = endpoint["method"].lower()
            assert path in openapi_paths, f"学习路线图中的接口不存在: {path}"
            assert method in openapi_paths[path], f"接口方法不匹配: {method.upper()} {path}"

    filters = client.get("/api/v1/learning/filters").json()
    assert filters["count"] >= 10
    examples = client.get("/api/v1/learning/examples").json()
    assert examples["count"] >= 5
    assert all("curl" in item["command"] for item in examples["examples"])
    exercises = client.get("/api/v1/learning/exercises").json()
    assert exercises["count"] >= 6
