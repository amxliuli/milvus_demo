"""
文件说明：索引生命周期、load/release、索引替换与 Milvus Lite 能力边界的端到端测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi.testclient import TestClient

COLLECTION_URL = "/api/v1/collections/test_chunks"
RECORDS_URL = f"{COLLECTION_URL}/records"


def _insert_sample(client: TestClient) -> None:
    response = client.post(
        RECORDS_URL,
        json={
            "id": "idx-doc:0",
            "text": "Milvus 向量数据库支持 HNSW 与 IVF_FLAT 索引，也支持 BM25 全文检索。",
            "doc_id": "idx-doc",
            "category": "milvus",
        },
    )
    assert response.status_code == 201


def test_release_and_load_state(client: TestClient) -> None:
    _insert_sample(client)

    released = client.post(f"{COLLECTION_URL}/release")
    assert released.status_code == 200
    assert released.json()["load_state"] == "NotLoad"
    assert client.get(COLLECTION_URL).json()["load_state"] == "NotLoad"

    loaded = client.post(f"{COLLECTION_URL}/load")
    assert loaded.status_code == 200
    assert loaded.json()["load_state"] == "Loaded"
    assert client.get(COLLECTION_URL).json()["load_state"] == "Loaded"

    flushed = client.post(f"{COLLECTION_URL}/flush")
    assert flushed.status_code == 200
    assert flushed.json()["flushed"] is True


def test_replace_dense_index_with_ivf_flat_l2(client: TestClient) -> None:
    _insert_sample(client)

    indexes = client.get(f"{COLLECTION_URL}/indexes").json()
    assert indexes["count"] == 2
    dense_index = next(item for item in indexes["indexes"] if item["field_name"] == "dense")
    assert dense_index["index_name"] == "dense_idx"
    assert dense_index["metric_type"] == "COSINE"
    assert dense_index["index_type"] == "AUTOINDEX"

    # 字段已有索引时再创建会返回 409，提示先删除旧索引
    conflict = client.post(
        f"{COLLECTION_URL}/indexes",
        json={"field_name": "dense", "index_type": "FLAT", "metric_type": "COSINE"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "index_already_exists"

    # 删除 dense 索引后：向量检索不可用，但 BM25 关键词检索仍可用
    dropped = client.delete(f"{COLLECTION_URL}/indexes/dense_idx")
    assert dropped.status_code == 200
    assert dropped.json()["dropped_index"] == "dense_idx"
    assert [item["index_name"] for item in dropped.json()["remaining_indexes"]] == ["sparse_bm25_idx"]

    vector_without_index = client.post("/api/v1/search/vector", json={"query": "Milvus 向量数据库", "top_k": 2})
    assert vector_without_index.status_code == 400
    assert vector_without_index.json()["error"]["code"] == "bad_request"
    assert "没有向量索引" in vector_without_index.json()["error"]["message"]

    keyword_still_works = client.post("/api/v1/search/keyword", json={"query": "Milvus 向量数据库", "top_k": 2})
    assert keyword_still_works.status_code == 200
    assert keyword_still_works.json()["hits"][0]["id"] == "idx-doc:0"

    # Milvus Lite 不支持 HNSW：返回带说明的 400，并且集合不会被破坏
    hnsw = client.post(
        f"{COLLECTION_URL}/indexes",
        json={"field_name": "dense", "index_type": "HNSW", "metric_type": "COSINE"},
    )
    assert hnsw.status_code == 400
    assert hnsw.json()["error"]["code"] == "milvus_error"
    assert "Milvus Lite" in hnsw.json()["error"]["message"]

    # 使用 Lite 支持的 IVF_FLAT + L2 重建索引
    created = client.post(
        f"{COLLECTION_URL}/indexes",
        json={
            "field_name": "dense",
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "index_name": "dense_ivf_l2",
            "params": {"nlist": 4},
        },
    )
    assert created.status_code == 201
    created_body = created.json()
    assert created_body["index_name"] == "dense_ivf_l2"
    assert created_body["index_type"] == "IVF_FLAT"
    assert created_body["metric_type"] == "L2"
    assert created_body["nlist"] == "4"

    # L2 距离越小越相似，检索参数 nprobe 生效
    searched = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库", "top_k": 2, "nprobe": 4},
    )
    assert searched.status_code == 200
    searched_body = searched.json()
    assert searched_body["hits"][0]["id"] == "idx-doc:0"
    assert searched_body["hits"][0]["score_type"] == "l2"
    assert searched_body["search_meta"]["metric_type"] == "L2"
    assert searched_body["search_meta"]["search_params"]["params"] == {"nprobe": 4}

    detail = client.get(f"{COLLECTION_URL}/indexes/dense_ivf_l2")
    assert detail.status_code == 200
    assert detail.json()["field_name"] == "dense"
    assert client.get(f"{COLLECTION_URL}/indexes/not_exists").status_code == 404
    assert client.delete(f"{COLLECTION_URL}/indexes/not_exists").status_code == 404


def test_lite_unsupported_capabilities_return_501(client: TestClient) -> None:
    _insert_sample(client)

    # compact 在 Lite 下不支持
    compact = client.post(f"{COLLECTION_URL}/compact")
    assert compact.status_code == 501
    assert compact.json()["error"]["code"] == "milvus_feature_not_supported"
    assert "Milvus Lite" in compact.json()["error"]["message"]

    partition_calls = [
        ("GET", f"{COLLECTION_URL}/partitions", None),
        ("POST", f"{COLLECTION_URL}/partitions", {"partition_name": "tenant_a"}),
        ("DELETE", f"{COLLECTION_URL}/partitions/tenant_a", None),
        ("POST", f"{COLLECTION_URL}/partitions/load", {"partition_names": ["tenant_a"]}),
        ("POST", f"{COLLECTION_URL}/partitions/release", {"partition_names": ["tenant_a"]}),
        ("GET", f"{COLLECTION_URL}/aliases", None),
        ("POST", f"{COLLECTION_URL}/aliases", {"alias": "knowledge_live"}),
        ("PUT", f"{COLLECTION_URL}/aliases/knowledge_live", None),
        ("DELETE", f"{COLLECTION_URL}/aliases/knowledge_live", None),
    ]
    for method, url, body in partition_calls:
        response = client.request(method, url, json=body)
        assert response.status_code == 501, f"{method} {url} -> {response.status_code} {response.text}"
        error = response.json()["error"]
        assert error["code"] == "milvus_feature_not_supported"
        assert "docker compose up -d" in error["message"]

    # 名称不合法时在进入 Milvus 前就由 Pydantic 拦截
    invalid = client.post(f"{COLLECTION_URL}/aliases", json={"alias": "1-invalid name"})
    assert invalid.status_code == 422
