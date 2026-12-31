"""
文件说明：RAG 文档入库、文档管理、文件上传、检索增强问答的端到端测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_seed_documents_list_and_detail(client: TestClient) -> None:
    seeded = client.post("/api/v1/rag/documents/seed")
    assert seeded.status_code == 201
    seed_body = seeded.json()
    assert seed_body["seeded_documents"] == 7
    assert seed_body["total_chunks"] == sum(item["chunk_count"] for item in seed_body["documents"])
    assert seed_body["total_chunks"] >= 7
    assert {item["doc_id"] for item in seed_body["documents"]} == {
        "milvus-intro",
        "milvus-index-metric",
        "milvus-hybrid-partition",
        "fastapi-rag-service",
        "rag-pipeline",
        "uv-python-project",
        "loguru-observability",
    }
    for item in seed_body["documents"]:
        assert item["embedding_provider"] == "hash"
        assert item["embedding_dim"] == 64
        assert item["chunk_ids"] == [f"{item['doc_id']}:{index}" for index in range(item["chunk_count"])]

    listed = client.get("/api/v1/rag/documents")
    assert listed.status_code == 200
    list_body = listed.json()
    assert list_body["total"] == 7
    assert sum(doc["chunk_count"] for doc in list_body["documents"]) == seed_body["total_chunks"]

    milvus_docs = client.get("/api/v1/rag/documents", params={"category": "milvus"}).json()
    assert milvus_docs["total"] == 3
    assert {doc["doc_id"] for doc in milvus_docs["documents"]} == {
        "milvus-intro",
        "milvus-index-metric",
        "milvus-hybrid-partition",
    }

    detail = client.get("/api/v1/rag/documents/milvus-index-metric")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["doc_id"] == "milvus-index-metric"
    assert detail_body["source"] == "milvus_索引与度量.md"
    assert detail_body["category"] == "milvus"
    assert detail_body["chunk_count"] == len(detail_body["chunks"]) >= 2
    chunk_indexes = [chunk["chunk_index"] for chunk in detail_body["chunks"]]
    assert chunk_indexes == sorted(chunk_indexes)
    for chunk in detail_body["chunks"]:
        assert chunk["text"]
        assert chunk["meta"]["chunk_total"] == detail_body["chunk_count"]
        assert chunk["id"] == f"milvus-index-metric:{chunk['chunk_index']}"

    missing = client.get("/api/v1/rag/documents/not-exists")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"


def test_rag_ask_without_llm_degrades_to_retrieval_only(client: TestClient) -> None:
    assert client.post("/api/v1/rag/documents/seed").status_code == 201

    response = client.post(
        "/api/v1/rag/ask",
        json={"question": "Milvus 的混合检索用什么融合排序器？", "top_k": 3, "mode": "hybrid"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer_source"] == "retrieval_only"
    assert body["mode"] == "hybrid"
    assert body["model"] is None
    assert body["warning"] is None
    assert len(body["contexts"]) == 3
    assert body["contexts"][0]["doc_id"] == "milvus-hybrid-partition"
    assert body["contexts"][0]["rank"] == 1
    assert body["contexts"][0]["score_type"] == "rrf"
    assert "RRFRanker" in body["contexts"][0]["text"]
    assert "WeightedRanker" in body["contexts"][0]["text"]
    assert body["search_meta"]["ranker"] == "rrf"
    assert "【参考资料】" in body["prompt"]
    assert "[1]" in body["prompt"]
    assert "Milvus 的混合检索用什么融合排序器？" in body["prompt"]
    assert "检索摘要" in body["answer"]
    assert "未配置 LLM_API_KEY" in body["answer"]
    assert "[1]" in body["answer"]

    # dense 模式 + category 预过滤
    dense = client.post(
        "/api/v1/rag/ask",
        json={"question": "索引和度量类型有哪些？", "top_k": 3, "mode": "dense", "category": "milvus"},
    )
    assert dense.status_code == 200
    dense_body = dense.json()
    assert dense_body["mode"] == "dense"
    assert dense_body["contexts"]
    assert all(context["category"] == "milvus" for context in dense_body["contexts"])
    assert dense_body["contexts"][0]["score_type"] == "cosine"
    assert dense_body["contexts"][0]["doc_id"] in {"milvus-index-metric", "milvus-intro"}

    # bm25 模式
    bm25 = client.post(
        "/api/v1/rag/ask",
        json={"question": "hybrid_search RRF", "top_k": 2, "mode": "bm25"},
    )
    assert bm25.status_code == 200
    bm25_body = bm25.json()
    assert bm25_body["mode"] == "bm25"
    assert bm25_body["contexts"][0]["doc_id"] == "milvus-hybrid-partition"
    assert all(context["score_type"] == "bm25" for context in bm25_body["contexts"])

    # use_llm=false 时即使配置了 LLM 也走摘要模式
    no_llm = client.post(
        "/api/v1/rag/ask",
        json={"question": "Milvus 索引", "top_k": 2, "use_llm": False},
    ).json()
    assert no_llm["answer_source"] == "retrieval_only"
    assert "use_llm=false" in no_llm["answer"]

    # 没有召回结果时给引导而不是编造
    none_found = client.post(
        "/api/v1/rag/ask",
        json={"question": "完全无关的问题", "top_k": 2, "category": "not_exists"},
    )
    assert none_found.status_code == 200
    none_body = none_found.json()
    assert none_body["contexts"] == []
    assert "没有检索到" in none_body["answer"]

    # candidate_k 必须 >= top_k
    invalid = client.post(
        "/api/v1/rag/ask",
        json={"question": "Milvus", "top_k": 5, "candidate_k": 2},
    )
    assert invalid.status_code == 422


def test_ingest_reingest_upload_and_delete_document(client: TestClient) -> None:
    long_content = "\n\n".join(
        f"第 {index} 段：" + "Milvus 支持向量检索。" * 18 for index in range(1, 4)
    )
    ingest_payload = {
        "doc_id": "my-doc",
        "source": "my.md",
        "category": "test",
        "tags": ["测试"],
        "meta": {"author": "amx"},
        "content": long_content,
        "chunk_size": 200,
        "chunk_overlap": 30,
    }
    first = client.post("/api/v1/rag/documents", json=ingest_payload)
    assert first.status_code == 201, first.text
    first_body = first.json()
    assert first_body["doc_id"] == "my-doc"
    assert first_body["chunk_count"] >= 3
    assert first_body["replaced_chunks"] == 0
    assert first_body["chunk_ids"] == [f"my-doc:{index}" for index in range(first_body["chunk_count"])]

    detail = client.get("/api/v1/rag/documents/my-doc").json()
    assert detail["chunk_count"] == first_body["chunk_count"]
    assert detail["tags"] == ["测试"]
    assert all(len(chunk["text"]) <= 200 for chunk in detail["chunks"])
    assert all(chunk["meta"]["author"] == "amx" for chunk in detail["chunks"])
    assert all(chunk["meta"]["chunk_total"] == first_body["chunk_count"] for chunk in detail["chunks"])

    # 同一 doc_id 重复入库：先删除旧切片，再写入新切片
    second_payload = {**ingest_payload, "content": "更新后的短文档，只包含一个切片。"}
    second = client.post("/api/v1/rag/documents", json=second_payload)
    assert second.status_code == 201
    second_body = second.json()
    assert second_body["chunk_count"] == 1
    assert second_body["replaced_chunks"] == first_body["chunk_count"]
    assert second_body["chunk_ids"] == ["my-doc:0"]

    detail_after = client.get("/api/v1/rag/documents/my-doc").json()
    assert detail_after["chunk_count"] == 1
    assert detail_after["chunks"][0]["text"] == "更新后的短文档，只包含一个切片。"
    assert client.post("/api/v1/collections/test_chunks/records/count", json={"filter": 'doc_id == "my-doc"'}).json()["count"] == 1

    # 上传 Markdown 文件
    upload = client.post(
        "/api/v1/rag/documents/upload",
        files={"file": ("upload_demo.md", "# 上传测试\n\n这是上传的文件内容，介绍 Milvus 分区与别名。".encode(), "text/markdown")},
        data={"category": "test", "tags": "上传, milvus", "source": "uploaded/demo.md"},
    )
    assert upload.status_code == 201, upload.text
    upload_body = upload.json()
    assert upload_body["source"] == "uploaded/demo.md"
    assert upload_body["category"] == "test"
    assert upload_body["chunk_count"] == 1
    upload_detail = client.get(f"/api/v1/rag/documents/{upload_body['doc_id']}").json()
    assert upload_detail["tags"] == ["上传", "milvus"]
    assert "分区与别名" in upload_detail["chunks"][0]["text"]

    listed = client.get("/api/v1/rag/documents", params={"category": "test"}).json()
    assert listed["total"] == 2

    # 上传非法文件：扩展名、空文件、非 UTF-8
    bad_suffix = client.post(
        "/api/v1/rag/documents/upload",
        files={"file": ("report.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert bad_suffix.status_code == 400
    empty_file = client.post(
        "/api/v1/rag/documents/upload",
        files={"file": ("empty.md", b"", "text/markdown")},
    )
    assert empty_file.status_code == 400
    bad_encoding = client.post(
        "/api/v1/rag/documents/upload",
        files={"file": ("gbk.md", b"\xff\xfe\x00", "text/markdown")},
    )
    assert bad_encoding.status_code == 400

    # 删除文档：先删上传文档，再删 my-doc
    deleted_upload = client.delete(f"/api/v1/rag/documents/{upload_body['doc_id']}")
    assert deleted_upload.status_code == 200
    assert deleted_upload.json()["deleted_chunks"] == 1
    assert client.get(f"/api/v1/rag/documents/{upload_body['doc_id']}").status_code == 404

    deleted = client.delete("/api/v1/rag/documents/my-doc")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] == 1
    assert client.get("/api/v1/rag/documents/my-doc").status_code == 404
    assert client.delete("/api/v1/rag/documents/my-doc").status_code == 404

    # 全部删除后文档列表为空（覆盖 Milvus Lite 空查询结果兼容逻辑）
    assert client.get("/api/v1/rag/documents").json() == {"total": 0, "documents": []}

    # 参数校验与空白内容
    bad_doc_id = client.post(
        "/api/v1/rag/documents",
        json={"doc_id": "../evil", "content": "非法 doc_id"},
    )
    assert bad_doc_id.status_code == 422
    blank = client.post("/api/v1/rag/documents", json={"content": "   \n\n  "})
    assert blank.status_code == 400
    assert blank.json()["error"]["code"] == "bad_request"


def test_hybrid_ask_falls_back_to_dense_when_collection_has_no_bm25(client: TestClient) -> None:
    # 删除默认集合，并以 enable_bm25=False 重新创建同名集合
    assert client.delete("/api/v1/collections/test_chunks").status_code == 200
    recreated = client.post("/api/v1/collections", json={"name": "test_chunks", "enable_bm25": False})
    assert recreated.status_code == 201

    ingested = client.post(
        "/api/v1/rag/documents",
        json={
            "doc_id": "fallback-doc",
            "content": "Milvus 支持混合检索，RRFRanker 用于融合排序。",
            "category": "milvus",
        },
    )
    assert ingested.status_code == 201

    # 默认 hybrid 自动降级为 dense，并给出 warning
    answer = client.post(
        "/api/v1/rag/ask",
        json={"question": "Milvus 混合检索融合排序器", "top_k": 2, "mode": "hybrid"},
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body["mode"] == "dense"
    assert body["contexts"]
    assert body["warning"] and "未启用 BM25" in body["warning"]
    assert body["search_meta"]["metric_type"] == "COSINE"

    # 显式 bm25 模式则报错
    bm25 = client.post(
        "/api/v1/rag/ask",
        json={"question": "Milvus 混合检索", "top_k": 2, "mode": "bm25"},
    )
    assert bm25.status_code == 400
    assert "BM25" in bm25.json()["error"]["message"]
