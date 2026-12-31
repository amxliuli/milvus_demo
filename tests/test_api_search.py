"""
文件说明：稠密向量检索、BM25 全文检索、混合检索与无 BM25 集合降级的端到端测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi.testclient import TestClient

RECORDS_URL = "/api/v1/collections/test_chunks/records"

SEARCH_RECORDS = [
    {
        "id": "search-a:0",
        "text": "Milvus 是一个向量数据库，支持稠密向量检索和 BM25 全文检索。",
        "doc_id": "search-a",
        "source": "a.md",
        "category": "milvus",
        "tags": ["向量", "rag"],
        "meta": {"order": 1},
    },
    {
        "id": "search-b:0",
        "text": "HNSW 索引的搜索参数是 ef，IVF_FLAT 索引的搜索参数是 nprobe，nprobe 越大召回越高。",
        "doc_id": "search-b",
        "source": "b.md",
        "category": "milvus",
        "tags": ["索引", "HNSW"],
        "meta": {"order": 2},
    },
    {
        "id": "search-c:0",
        "text": "FastAPI 是 Python Web 框架，适合构建 RAG 服务的 API 层。",
        "doc_id": "search-c",
        "source": "c.md",
        "category": "fastapi",
        "tags": ["python", "api"],
        "meta": {"order": 3},
    },
    {
        "id": "search-d:0",
        "text": "RAG 的流程包括文档切分、向量化、检索和生成答案。",
        "doc_id": "search-d",
        "source": "d.md",
        "category": "rag",
        "tags": ["rag"],
        "meta": {"order": 4},
    },
]


def _seed(client: TestClient) -> None:
    response = client.post(f"{RECORDS_URL}/batch", json={"records": SEARCH_RECORDS})
    assert response.status_code == 201, response.text
    assert response.json()["insert_count"] == len(SEARCH_RECORDS)


def test_vector_search_filter_offset_and_range(client: TestClient) -> None:
    _seed(client)

    response = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库检索", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "dense"
    assert body["collection_name"] == "test_chunks"
    assert body["total"] == 2
    assert body["hits"][0]["id"] == "search-a:0"
    assert body["hits"][0]["score_type"] == "cosine"
    assert body["hits"][0]["category"] == "milvus"
    assert body["hits"][0]["tags"] == ["向量", "rag"]
    assert body["hits"][0]["text"]
    assert body["hits"][0]["score"] >= body["hits"][1]["score"]
    assert body["search_meta"]["metric_type"] == "COSINE"
    assert body["search_meta"]["offset"] == 0

    # 预过滤：只在 category == fastapi 的子集里检索
    filtered = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库检索", "top_k": 3, "filter": 'category == "fastapi"'},
    )
    assert filtered.status_code == 200
    filtered_hits = filtered.json()["hits"]
    assert [hit["id"] for hit in filtered_hits] == ["search-c:0"]
    assert all(hit["category"] == "fastapi" for hit in filtered_hits)

    # 过滤后无结果时返回空列表而不是报错
    empty = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus", "top_k": 3, "filter": 'category == "not_exists"'},
    )
    assert empty.status_code == 200
    assert empty.json()["total"] == 0
    assert empty.json()["hits"] == []

    # offset 浅分页：第二页第一条应等于不分页时的第二条
    full = client.post("/api/v1/search/vector", json={"query": "Milvus 向量数据库检索", "top_k": 3}).json()
    paged = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库检索", "top_k": 2, "offset": 1},
    ).json()
    assert paged["search_meta"]["offset"] == 1
    assert len(paged["hits"]) == 2
    assert paged["hits"][0]["id"] == full["hits"][1]["id"]

    # 指定 output_fields：只返回 text，不返回 meta/tags 等字段
    minimal = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库检索", "top_k": 2, "output_fields": ["text"]},
    )
    assert minimal.status_code == 200
    assert minimal.json()["hits"][0]["text"]
    assert minimal.json()["hits"][0]["meta"] is None
    assert minimal.json()["hits"][0]["category"] is None

    # 范围检索（COSINE：radius < score <= range_filter）
    ranged = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus 向量数据库检索", "top_k": 5, "radius": 0.2, "range_filter": 1.0},
    )
    assert ranged.status_code == 200
    ranged_hits = ranged.json()["hits"]
    assert len(ranged_hits) >= 1
    assert all(0.2 < hit["score"] <= 1.0 for hit in ranged_hits)
    assert ranged.json()["search_meta"]["search_params"]["params"] == {"radius": 0.2, "range_filter": 1.0}

    # 只传 radius 不传 range_filter -> 422
    bad_range = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus", "top_k": 3, "radius": 0.5},
    )
    assert bad_range.status_code == 422

    # 输出向量字段 -> 422
    vector_output = client.post(
        "/api/v1/search/vector",
        json={"query": "Milvus", "top_k": 3, "output_fields": ["dense"]},
    )
    assert vector_output.status_code == 422


def test_keyword_search_bm25(client: TestClient) -> None:
    _seed(client)

    response = client.post("/api/v1/search/keyword", json={"query": "nprobe ef HNSW", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "bm25"
    assert body["hits"][0]["id"] == "search-b:0"
    assert body["hits"][0]["score_type"] == "bm25"
    assert body["hits"][0]["score"] > 0
    assert body["search_meta"]["metric_type"] == "BM25"
    assert body["search_meta"]["anns_field"] == "sparse"
    assert body["search_meta"]["analyzer"] == "chinese"

    filtered = client.post(
        "/api/v1/search/keyword",
        json={"query": "nprobe ef HNSW", "top_k": 3, "filter": 'category == "fastapi"'},
    )
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 0

    empty = client.post("/api/v1/search/keyword", json={"query": "zzzznotexist", "top_k": 3})
    assert empty.status_code == 200
    assert empty.json()["hits"] == []


def test_hybrid_search_rrf_and_weighted(client: TestClient) -> None:
    _seed(client)

    rrf = client.post(
        "/api/v1/search/hybrid",
        json={"query": "HNSW 索引搜索参数 nprobe", "top_k": 3, "ranker": "rrf"},
    )
    assert rrf.status_code == 200
    rrf_body = rrf.json()
    assert rrf_body["mode"] == "hybrid"
    assert rrf_body["hits"][0]["id"] == "search-b:0"
    assert rrf_body["hits"][0]["score_type"] == "rrf"
    assert rrf_body["search_meta"]["ranker"] == "rrf"
    assert rrf_body["search_meta"]["rrf_k"] == 60
    assert rrf_body["search_meta"]["anns_fields"] == ["dense", "sparse"]
    scores = [hit["score"] for hit in rrf_body["hits"]]
    assert scores == sorted(scores, reverse=True)

    # WeightedRanker：关键词权重更高时，包含 nprobe/ef/HNSW 的文档仍排第一
    weighted = client.post(
        "/api/v1/search/hybrid",
        json={
            "query": "nprobe ef HNSW 索引",
            "top_k": 3,
            "ranker": "weighted",
            "dense_weight": 0.2,
        },
    )
    assert weighted.status_code == 200
    weighted_body = weighted.json()
    assert weighted_body["hits"][0]["id"] == "search-b:0"
    assert weighted_body["hits"][0]["score_type"] == "weighted"
    assert weighted_body["search_meta"]["dense_weight"] == 0.2
    assert weighted_body["search_meta"]["sparse_weight"] == 0.8

    # 混合检索同样支持标量预过滤
    filtered = client.post(
        "/api/v1/search/hybrid",
        json={"query": "FastAPI Python RAG", "top_k": 3, "filter": 'category == "rag"'},
    )
    assert filtered.status_code == 200
    assert all(hit["category"] == "rag" for hit in filtered.json()["hits"])

    # candidate_k 必须 >= top_k；ranker 只能 rrf / weighted
    invalid_candidates = client.post(
        "/api/v1/search/hybrid",
        json={"query": "Milvus", "top_k": 5, "candidate_k": 2},
    )
    assert invalid_candidates.status_code == 422
    invalid_ranker = client.post(
        "/api/v1/search/hybrid",
        json={"query": "Milvus", "top_k": 2, "ranker": "unknown"},
    )
    assert invalid_ranker.status_code == 422


def test_collection_without_bm25_rejects_keyword_and_hybrid(client: TestClient) -> None:
    assert client.delete("/api/v1/collections/test_chunks").status_code == 200
    created = client.post(
        "/api/v1/collections",
        json={"name": "no_bm25", "enable_bm25": False},
    )
    assert created.status_code == 201

    inserted = client.post(
        "/api/v1/collections/no_bm25/records",
        json={"id": "plain:0", "text": "Milvus 是一个向量数据库，但没有开启 BM25。", "category": "milvus"},
    )
    assert inserted.status_code == 201

    vector = client.post("/api/v1/search/vector?collection_name=no_bm25", json={"query": "Milvus 向量数据库", "top_k": 2})
    assert vector.status_code == 200
    assert vector.json()["hits"][0]["id"] == "plain:0"

    keyword = client.post("/api/v1/search/keyword?collection_name=no_bm25", json={"query": "Milvus", "top_k": 2})
    assert keyword.status_code == 400
    assert keyword.json()["error"]["code"] == "bad_request"
    assert "BM25" in keyword.json()["error"]["message"]

    hybrid = client.post("/api/v1/search/hybrid?collection_name=no_bm25", json={"query": "Milvus", "top_k": 2})
    assert hybrid.status_code == 400
    assert "BM25" in hybrid.json()["error"]["message"]
