"""
文件说明：向量检索、BM25 全文检索、混合检索的请求与响应模型。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.db.schema import VECTOR_FIELDS


class SearchBaseRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000, description="查询文本；服务端会自动向量化或分词")
    top_k: int = Field(default=5, ge=1, le=100, description="返回最相关的 top_k 条结果")
    filter: str = Field(
        default="",
        description='标量过滤表达式（先过滤再检索），例如 category == "milvus" and ARRAY_CONTAINS(tags, "rag")',
    )
    output_fields: list[str] | None = Field(
        default=None,
        description="需要返回的标量字段；不填返回默认标量字段，不支持 dense/sparse",
    )

    @field_validator("output_fields")
    @classmethod
    def validate_output_fields(cls, value: list[str] | None) -> list[str] | None:
        if value and any(field in VECTOR_FIELDS for field in value):
            raise ValueError("output_fields 不支持 dense / sparse 向量字段")
        return value


class VectorSearchRequest(SearchBaseRequest):
    """稠密向量检索（ANN）。"""

    offset: int = Field(default=0, ge=0, le=10000, description="分页偏移量；与 top_k 配合使用，但深分页性能较差")
    ef: int | None = Field(default=None, ge=1, le=4096, description="HNSW 搜索参数 ef，越大越准越慢；仅 HNSW 索引生效")
    nprobe: int | None = Field(default=None, ge=1, le=65536, description="IVF 搜索参数 nprobe，越大越准越慢；仅 IVF 系索引生效")
    radius: float | None = Field(
        default=None,
        description="范围检索下界/上界，必须与 range_filter 一起使用；如 COSINE 取 similarity > radius 且 <= range_filter",
    )
    range_filter: float | None = Field(default=None, description="范围检索的另一端边界，必须与 radius 一起使用")

    @model_validator(mode="after")
    def validate_range(self) -> VectorSearchRequest:
        if (self.radius is None) != (self.range_filter is None):
            raise ValueError("范围检索必须同时提供 radius 与 range_filter")
        return self


class KeywordSearchRequest(SearchBaseRequest):
    """BM25 全文检索（稀疏向量）。"""


class HybridSearchRequest(SearchBaseRequest):
    """混合检索：dense 语义召回 + BM25 关键词召回，再融合排序。"""

    ranker: Literal["rrf", "weighted"] = Field(
        default="rrf",
        description="融合策略：rrf（Reciprocal Rank Fusion，按排名融合）或 weighted（归一化分数加权）",
    )
    dense_weight: float = Field(default=0.7, gt=0, lt=1, description="weighted 策略下稠密向量的权重，稀疏权重为 1-dense_weight")
    rrf_k: int = Field(default=60, ge=1, le=1000, description="RRF 公式中的平滑常数 k，常用 60")
    candidate_k: int = Field(default=20, ge=1, le=200, description="每路召回的候选数量，再融合取 top_k")

    @model_validator(mode="after")
    def validate_candidate_k(self) -> HybridSearchRequest:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k 必须大于或等于 top_k")
        return self


class SearchHit(BaseModel):
    """统一的命中结果结构。score_type 说明分数含义，不同模式的分数不可直接横向比较。"""

    id: str = Field(description="主键（doc_id:chunk_index）")
    score: float = Field(description="相似度/融合分数；cosine/ip/bm25/rrf/weighted 越大越相关，l2 越小越相关")
    score_type: str = Field(description="分数类型：cosine / ip / l2 / bm25 / rrf / weighted")
    text: str | None = Field(default=None, description="切片原文")
    doc_id: str | None = Field(default=None, description="逻辑文档 ID")
    chunk_index: int | None = Field(default=None, description="切片序号")
    source: str | None = Field(default=None, description="来源")
    category: str | None = Field(default=None, description="分类")
    tags: list[str] | None = Field(default=None, description="标签")
    meta: dict[str, Any] | None = Field(default=None, description="JSON 元数据")
    created_at: int | None = Field(default=None, description="写入时间戳（Unix 秒）")
    extra: dict[str, Any] = Field(default_factory=dict, description="动态字段（Schema 之外通过 extra 写入的字段）")


class SearchResponse(BaseModel):
    collection_name: str
    query: str
    mode: Literal["dense", "bm25", "hybrid"]
    top_k: int
    total: int = Field(description="本次返回的命中数量")
    elapsed_ms: float
    search_meta: dict[str, Any] = Field(default_factory=dict, description="本次检索使用的参数、ranker、metric 等信息")
    hits: list[SearchHit]
