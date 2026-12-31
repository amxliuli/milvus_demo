"""
文件说明：RAG 文档入库与问答的请求 / 响应模型。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.models.search import SearchHit


class IngestDocumentRequest(BaseModel):
    """把一篇文档切分、向量化并写入 Milvus。"""

    content: str = Field(min_length=1, max_length=200_000, description="文档全文（纯文本 / Markdown 文本）")
    source: str = Field(default="inline", max_length=512, description="来源文件名或 URL；文件上传接口会自动使用文件名")
    doc_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$",
        description="文档 ID；不填则根据 source + content 的 SHA1 生成，同一内容重复入库会幂等覆盖",
    )
    category: str = Field(default="general", max_length=64, description="分类，用于检索过滤")
    tags: list[str] = Field(default_factory=list, max_length=16, description="标签，最多 16 个")
    meta: dict[str, Any] = Field(default_factory=dict, description="文档级元数据，会写入每个切片的 meta 字段")
    chunk_size: int | None = Field(default=None, ge=100, le=4000, description="切片最大字符数，不填使用 CHUNK_SIZE")
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000, description="相邻切片重叠字符数，不填使用 CHUNK_OVERLAP")

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, tags: list[str]) -> list[str]:
        for tag in tags:
            if not tag or len(tag) > 64:
                raise ValueError("每个 tag 长度必须在 1~64 之间")
        return tags

    @model_validator(mode="after")
    def validate_chunk_params(self) -> IngestDocumentRequest:
        if self.chunk_size is not None and self.chunk_overlap is not None and self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        return self


class IngestDocumentResponse(BaseModel):
    doc_id: str
    source: str
    category: str
    chunk_count: int
    chunk_ids: list[str]
    collection_name: str
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    replaced_chunks: int = Field(default=0, description="同一 doc_id 被覆盖前删除的旧切片数量")
    elapsed_ms: float


class ChunkItem(BaseModel):
    id: str
    doc_id: str
    chunk_index: int
    text: str
    source: str
    category: str
    tags: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: int
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    doc_id: str
    source: str
    category: str
    chunk_count: int
    tags: list[str] = Field(default_factory=list)
    created_at: int
    updated_at: int


class DocumentDetail(DocumentSummary):
    chunks: list[ChunkItem]


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentSummary]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted_chunks: int
    message: str


class SeedResponse(BaseModel):
    seeded_documents: int
    total_chunks: int
    documents: list[IngestDocumentResponse]


class AskRequest(BaseModel):
    """RAG 问答：检索 -> 拼接上下文与 Prompt -> 调用 LLM（未配置时降级为检索摘要）。"""

    question: str = Field(min_length=1, max_length=2000, description="用户问题")
    top_k: int | None = Field(default=None, ge=1, le=20, description="最终保留的上下文数量，不填使用 RAG_TOP_K")
    candidate_k: int | None = Field(default=None, ge=1, le=100, description="召回候选数量，不填使用 max(RAG_CANDIDATE_K, top_k)")
    mode: Literal["dense", "bm25", "hybrid"] = Field(default="hybrid", description="检索模式：dense 语义 / bm25 关键词 / hybrid 混合")
    category: str | None = Field(default=None, max_length=64, description="只在指定分类内检索")
    source: str | None = Field(default=None, max_length=512, description="只在指定来源内检索")
    min_score: float | None = Field(
        default=None,
        description="最低分数阈值（可选）。cosine/ip/bm25/rrf/weighted 分数 >= 阈值保留；l2 分数 <= 阈值保留；默认不过滤",
    )
    use_llm: bool = Field(default=True, description="是否调用 LLM 生成答案；未配置 LLM_API_KEY 时自动降级为检索摘要")

    @model_validator(mode="after")
    def validate_candidates(self) -> AskRequest:
        if self.top_k is not None and self.candidate_k is not None and self.candidate_k < self.top_k:
            raise ValueError("candidate_k 必须大于或等于 top_k")
        return self


class RetrievedContext(SearchHit):
    rank: int = Field(description="重排后的引用编号，从 1 开始，与 Prompt 中的 [1][2] 对应")


class AskResponse(BaseModel):
    question: str
    answer: str
    answer_source: Literal["llm", "retrieval_only"] = Field(description="llm 表示模型生成；retrieval_only 表示未配置 LLM 时的检索摘要降级")
    mode: str
    contexts: list[RetrievedContext]
    search_meta: dict[str, Any] = Field(default_factory=dict, description="本次检索使用的检索参数、metric / ranker 等信息")
    prompt: str = Field(description="实际发送给 LLM 的完整上下文 Prompt，便于学习与调试")
    model: str | None = Field(default=None, description="实际调用的 LLM 模型")
    usage: dict[str, Any] | None = Field(default=None, description="LLM token 用量（若服务返回）")
    warning: str | None = Field(default=None, description="降级或调用失败时的提示")
    elapsed_ms: float
