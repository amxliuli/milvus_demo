"""
文件说明：集合、索引、分区、别名的请求模型。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

MILVUS_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,254}$"


class CreateCollectionRequest(BaseModel):
    """创建集合请求。集合的 Schema 固定为本 Demo 的标准结构，维度与当前 embedding 维度一致。"""

    name: str | None = Field(
        default=None,
        pattern=MILVUS_NAME_PATTERN,
        description="集合名称；不填则使用配置项 COLLECTION_NAME",
        examples=["knowledge_chunks"],
    )
    description: str = Field(default="Milvus 学习 Demo 的知识切片集合", max_length=255)
    metric_type: Literal["COSINE", "IP", "L2"] = Field(
        default="COSINE",
        description="稠密向量度量方式：COSINE 余弦相似度 / IP 内积 / L2 欧氏距离",
    )
    dense_index_type: str = Field(
        default="AUTOINDEX",
        description=(
            "稠密索引类型：Milvus Lite 支持 AUTOINDEX / FLAT / IVF_FLAT；"
            "Standalone 还支持 HNSW / IVF_SQ8 / IVF_PQ / SCANN / DISKANN"
        ),
        examples=["AUTOINDEX"],
    )
    consistency_level: Literal["Strong", "Session", "Bounded", "Eventually"] = Field(
        default="Strong",
        description="一致性级别：Strong 强一致（读己之写，演示最直观）；Session / Bounded / Eventually 延迟更低",
    )
    enable_bm25: bool = Field(
        default=True,
        description="是否启用 BM25 全文检索（增加 sparse 字段、BM25 Function 与稀疏索引）",
    )
    bm25_analyzer: Literal["standard", "english", "chinese"] | None = Field(
        default=None,
        description="BM25 分词器，不填使用配置项 BM25_ANALYZER（默认 chinese，对中英文混排更友好）",
    )


class CreateIndexRequest(BaseModel):
    """在已有字段上创建自定义索引（演示索引类型与搜索参数）。"""

    field_name: str = Field(default="dense", description="向量字段名：dense 或 sparse")
    index_type: str | None = Field(
        default=None,
        description="索引类型；dense 默认 AUTOINDEX，sparse 默认 SPARSE_INVERTED_INDEX",
        examples=["HNSW", "IVF_FLAT", "IVF_SQ8", "AUTOINDEX"],
    )
    metric_type: str | None = Field(
        default=None,
        description="度量类型；dense 默认取 DEFAULT_METRIC_TYPE，sparse 默认 BM25",
    )
    index_name: str | None = Field(
        default=None,
        pattern=MILVUS_NAME_PATTERN,
        description="索引名称；不填则按字段与类型自动生成",
    )
    params: dict[str, Any] | None = Field(
        default=None,
        description='建索引参数，例如 HNSW 的 {"M": 16, "efConstruction": 200}，IVF 的 {"nlist": 128}',
    )


class AliasRequest(BaseModel):
    alias: str = Field(pattern=MILVUS_NAME_PATTERN, description="别名，例如 knowledge_live", examples=["knowledge_live"])


class PartitionCreateRequest(BaseModel):
    partition_name: str = Field(pattern=MILVUS_NAME_PATTERN, description="分区名称", examples=["tenant_a"])


class PartitionNamesRequest(BaseModel):
    partition_names: list[str] = Field(min_length=1, description="分区名称列表", examples=[["tenant_a"]])
