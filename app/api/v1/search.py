"""
文件说明：检索路由：稠密向量检索 / BM25 全文检索 / 混合检索。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from time import perf_counter

from fastapi import APIRouter, Query

from app.api.deps import MilvusDep, SettingsDep, resolve_collection_name
from app.models.search import (
    HybridSearchRequest,
    KeywordSearchRequest,
    SearchResponse,
    VectorSearchRequest,
)

router = APIRouter(prefix="/search", tags=["检索：向量 / BM25 / 混合"])

COLLECTION_QUERY = Query(default=None, description="集合名称；不填使用配置项 COLLECTION_NAME")


@router.post("/vector", response_model=SearchResponse, summary="稠密向量检索（支持预过滤 / offset / 范围检索）")
def vector_search(payload: VectorSearchRequest, milvus: MilvusDep, settings: SettingsDep, collection_name: str | None = COLLECTION_QUERY) -> SearchResponse:
    """
    学习参数：
    - filter：先做标量过滤，再在子集内做 ANN 检索；
    - ef / nprobe：只对 HNSW / IVF 系索引生效；
    - radius + range_filter：范围检索（COSINE/IP 取 radius < score <= range_filter）。
    """
    name = resolve_collection_name(collection_name, settings)
    start = perf_counter()
    hits, meta = milvus.vector_search(
        name,
        payload.query,
        top_k=payload.top_k,
        filter=payload.filter,
        output_fields=payload.output_fields,
        offset=payload.offset,
        ef=payload.ef,
        nprobe=payload.nprobe,
        radius=payload.radius,
        range_filter=payload.range_filter,
    )
    return SearchResponse(
        collection_name=name,
        query=payload.query,
        mode="dense",
        top_k=payload.top_k,
        total=len(hits),
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
        search_meta=meta,
        hits=hits,
    )


@router.post("/keyword", response_model=SearchResponse, summary="BM25 全文检索（稀疏向量）")
def keyword_search(payload: KeywordSearchRequest, milvus: MilvusDep, settings: SettingsDep, collection_name: str | None = COLLECTION_QUERY) -> SearchResponse:
    """查询字符串直接传给 sparse 字段，由 Milvus 分析器分词并计算 BM25 分数（越大越相关）。"""
    name = resolve_collection_name(collection_name, settings)
    start = perf_counter()
    hits, meta = milvus.keyword_search(
        name,
        payload.query,
        top_k=payload.top_k,
        filter=payload.filter,
        output_fields=payload.output_fields,
    )
    return SearchResponse(
        collection_name=name,
        query=payload.query,
        mode="bm25",
        top_k=payload.top_k,
        total=len(hits),
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
        search_meta=meta,
        hits=hits,
    )


@router.post("/hybrid", response_model=SearchResponse, summary="混合检索：dense + BM25，RRF / Weighted 融合")
def hybrid_search(payload: HybridSearchRequest, milvus: MilvusDep, settings: SettingsDep, collection_name: str | None = COLLECTION_QUERY) -> SearchResponse:
    """
    学习参数：
    - ranker=rrf：按两路排名融合，score 典型范围约 0.016~0.033（k=60），无需调权重；
    - ranker=weighted：先归一化两路分数再加权，dense_weight=0.7 表示语义 0.7、关键词 0.3。
    """
    name = resolve_collection_name(collection_name, settings)
    start = perf_counter()
    hits, meta = milvus.hybrid_search(
        name,
        payload.query,
        top_k=payload.top_k,
        filter=payload.filter,
        output_fields=payload.output_fields,
        ranker=payload.ranker,
        dense_weight=payload.dense_weight,
        rrf_k=payload.rrf_k,
        candidate_k=payload.candidate_k,
    )
    return SearchResponse(
        collection_name=name,
        query=payload.query,
        mode="hybrid",
        top_k=payload.top_k,
        total=len(hits),
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
        search_meta=meta,
        hits=hits,
    )
