"""
文件说明：记录写入、Upsert、标量查询、过滤表达式、删除接口的端到端测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi.testclient import TestClient

BASE = "/api/v1/collections/test_chunks/records"


def _record_1() -> dict:
    return {
        "id": "manual-1:0",
        "text": "Milvus 是一个向量数据库，支持向量检索和 BM25 全文检索。",
        "doc_id": "manual-1",
        "chunk_index": 0,
        "source": "manual.md",
        "category": "milvus",
        "tags": ["rag", "向量"],
        "meta": {"order": 1, "level": "入门"},
        "extra": {"tenant": "team_a"},
    }


def test_insert_upsert_get_query_and_filters(client: TestClient) -> None:
    created = client.post(BASE, json=_record_1())
    assert created.status_code == 201
    assert created.json() == {"collection_name": "test_chunks", "insert_count": 1, "ids": ["manual-1:0"]}

    batch = client.post(
        f"{BASE}/batch",
        json={
            "records": [
                {
                    "id": "manual-2:0",
                    "text": "FastAPI 是 Python Web 框架，适合构建 RAG 服务的 API 层。",
                    "doc_id": "manual-2",
                    "source": "fastapi.md",
                    "category": "fastapi",
                    "tags": ["python", "api"],
                    "meta": {"order": 2, "level": "入门"},
                },
                {
                    "id": "manual-3:0",
                    "text": "HNSW 索引的搜索参数是 ef，IVF_FLAT 索引的搜索参数是 nprobe。",
                    "doc_id": "manual-3",
                    "source": "index.md",
                    "category": "milvus",
                    "tags": ["索引", "HNSW"],
                    "meta": {"order": 3, "level": "进阶"},
                },
            ]
        },
    )
    assert batch.status_code == 201
    assert batch.json()["insert_count"] == 2

    fetched = client.get(f"{BASE}/manual-1:0")
    assert fetched.status_code == 200
    record = fetched.json()
    assert record["text"] == _record_1()["text"]
    assert record["tags"] == ["rag", "向量"]
    assert record["meta"] == {"order": 1, "level": "入门"}

    # Upsert 是整行覆盖：传入完整记录并修改 text 与 meta["order"]
    updated = _record_1()
    updated["text"] = "Milvus 是一个云原生向量数据库，支持 dense 向量检索与 BM25 全文检索。"
    updated["meta"] = {"order": 10, "level": "入门"}
    upserted = client.put(BASE, json=updated)
    assert upserted.status_code == 200
    assert upserted.json()["upsert_count"] == 1
    assert client.get(f"{BASE}/manual-1:0").json()["meta"]["order"] == 10

    # 过滤表达式：字符串、数组、JSON、动态字段、LIKE
    def query(filter_expr: str, **extra: object) -> list[dict]:
        response = client.post(f"{BASE}/query", json={"filter": filter_expr, "limit": 10, **extra})
        assert response.status_code == 200, response.text
        return response.json()["records"]

    assert {row["id"] for row in query('category == "milvus"')} == {"manual-1:0", "manual-3:0"}
    assert [row["id"] for row in query('ARRAY_CONTAINS(tags, "rag")')] == ["manual-1:0"]
    assert {row["id"] for row in query('meta["order"] >= 2')} == {"manual-1:0", "manual-2:0", "manual-3:0"}
    assert [row["id"] for row in query('tenant == "team_a"')] == ["manual-1:0"]
    assert len(query('doc_id like "manual%"')) == 3
    assert [row["id"] for row in query('category == "milvus" and chunk_index == 0 and meta["level"] == "进阶"')] == [
        "manual-3:0"
    ]
    assert query('category == "not_exists"') == []

    # output_fields 只返回指定标量字段
    limited = query("", output_fields=["text"])
    assert len(limited) == 3
    assert all("text" in row and "meta" not in row for row in limited)

    vector_field = client.post(f"{BASE}/query", json={"filter": "", "output_fields": ["dense"]})
    assert vector_field.status_code == 422
    assert vector_field.json()["error"]["code"] == "validation_error"

    # count(*) 与 query 结果一致
    count = client.post(f"{BASE}/count", json={"filter": 'category == "milvus"'})
    assert count.status_code == 200
    assert count.json()["count"] == 2
    assert client.post(f"{BASE}/count", json={}).json()["count"] == 3


def test_delete_by_id_filter_and_error_cases(client: TestClient) -> None:
    for doc_id, category in [("d1", "milvus"), ("d2", "fastapi"), ("d3", "milvus")]:
        response = client.post(
            BASE,
            json={
                "id": f"{doc_id}:0",
                "doc_id": doc_id,
                "text": f"测试文档 {doc_id}，用于删除接口测试。",
                "category": category,
            },
        )
        assert response.status_code == 201

    # 说明：insert 是追加语义，不同 Milvus 版本/部署形态对“重复主键 insert”的处理可能不同
    # （可能保留重复实体，也可能覆盖旧实体），需要幂等覆盖时请使用 upsert。
    deleted = client.delete(f"{BASE}/d2:0")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_count"] == 1

    missing = client.get(f"{BASE}/d2:0")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "record_not_found"

    # Milvus Lite 空结果集可能触发 Unsupported data type: 0，服务层已兼容
    empty = client.post(f"{BASE}/query", json={"filter": 'doc_id == "d2"', "limit": 10})
    assert empty.status_code == 200
    assert empty.json()["records"] == []

    by_filter = client.post(f"{BASE}/delete", json={"filter": 'category == "milvus"'})
    assert by_filter.status_code == 200
    assert by_filter.json()["deleted_count"] == 2
    assert client.post(f"{BASE}/count", json={}).json()["count"] == 0

    # 参数校验：ids 与 filter 必须二选一
    both = client.post(f"{BASE}/delete", json={"ids": ["d1:0"], "filter": 'category == "milvus"'})
    assert both.status_code == 422
    neither = client.post(f"{BASE}/delete", json={})
    assert neither.status_code == 422

    no_filter = client.post(f"{BASE}/delete", json={"filter": "   "})
    assert no_filter.status_code == 422

    # 主键不允许包含 "/"，否则无法通过路径参数访问
    bad_id = client.post(BASE, json={"id": "bad/id", "text": "非法主键"})
    assert bad_id.status_code == 400
    assert bad_id.json()["error"]["code"] == "bad_request"

    # 非法过滤表达式由 Milvus 报错并返回 400
    bad_filter = client.post(f"{BASE}/query", json={"filter": "category ====", "limit": 10})
    assert bad_filter.status_code == 400
    assert bad_filter.json()["error"]["code"] == "milvus_error"


def test_upsert_requires_id(client: TestClient) -> None:
    missing_id = client.put(BASE, json={"text": "没有主键的 upsert"})
    assert missing_id.status_code == 422
    assert missing_id.json()["error"]["code"] == "validation_error"
