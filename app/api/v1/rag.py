"""
文件说明：RAG 路由：文档入库（JSON / 文件上传 / 示例数据）、文档管理、检索增强问答。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, File, Form, Query, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import RagDep
from app.core.exceptions import AppError, BadRequestError
from app.models.rag import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentDetail,
    DocumentListResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    SeedResponse,
)

router = APIRouter(prefix="/rag", tags=["RAG 实战"])

ALLOWED_UPLOAD_SUFFIXES = {".txt", ".md", ".markdown"}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_DOCUMENT_CHARS = 200_000


@router.post(
    "/documents/upload",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="上传 .txt / .md 文件并入库",
)
async def upload_document(
    rag: RagDep,
    file: UploadFile = File(..., description="UTF-8 编码的纯文本或 Markdown 文件，最大 2MB"),
    category: str = Form(default="general", description="文档分类"),
    tags: str = Form(default="", description="标签，多个用英文或中文逗号分隔，例如：milvus,rag"),
    source: str | None = Form(default=None, description="来源标识，默认使用文件名"),
) -> IngestDocumentResponse:
    """学习点：上传接口只做 IO 与校验，同步的 Milvus 操作通过线程池执行，避免阻塞事件循环。"""
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise BadRequestError(
            f"只支持上传 {sorted(ALLOWED_UPLOAD_SUFFIXES)} 文件，当前文件：{filename or '未知'}"
        )

    raw = await file.read()
    if not raw:
        raise BadRequestError("上传的文件内容为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise AppError("文件大小超过 2MB 限制", code="file_too_large", status_code=413)

    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BadRequestError("文件必须是 UTF-8 编码的纯文本；PDF / Word 请先提取文本") from exc

    if not content.strip():
        raise BadRequestError("文件内容为空白，无法入库")
    if len(content) > MAX_DOCUMENT_CHARS:
        raise BadRequestError(f"文件文本长度超过 {MAX_DOCUMENT_CHARS} 字符限制，请拆分后上传")

    tag_list = [item.strip() for item in re.split(r"[,，]", tags) if item.strip()]
    if len(tag_list) > 16:
        raise BadRequestError("标签数量不能超过 16 个")
    if any(len(item) > 64 for item in tag_list):
        raise BadRequestError("单个标签长度不能超过 64 个字符")
    if len(category) > 64:
        raise BadRequestError("category 长度不能超过 64 个字符")

    source_name = (source or filename or "upload").strip() or "upload"
    if len(source_name) > 512:
        raise BadRequestError("source 长度不能超过 512 个字符")

    payload = IngestDocumentRequest(
        content=content,
        source=source_name,
        category=category.strip() or "general",
        tags=tag_list,
    )
    # rag.ingest_document 是同步阻塞函数（Embedding + Milvus），放到线程池执行
    return await run_in_threadpool(rag.ingest_document, payload)


@router.post(
    "/documents/seed",
    response_model=SeedResponse,
    status_code=status.HTTP_201_CREATED,
    summary="导入 7 篇内置示例文档（可重复执行）",
)
def seed_documents(rag: RagDep) -> SeedResponse:
    """一键写入 Milvus / RAG / FastAPI / uv / loguru 等主题的示例文档，便于立即体验检索与问答。"""
    return rag.seed_demo()


@router.post(
    "/documents",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="JSON 提交一篇文档并入库（切分 -> 向量化 -> 写入 Milvus）",
)
def ingest_document(payload: IngestDocumentRequest, rag: RagDep) -> IngestDocumentResponse:
    """同一 doc_id 重新入库时会先删除旧切片再写入新切片，实现文档更新。"""
    return rag.ingest_document(payload)


@router.get("/documents", response_model=DocumentListResponse, summary="查看已入库文档列表")
def list_documents(
    rag: RagDep,
    category: str | None = Query(default=None, description="按分类过滤，例如 milvus / rag / fastapi"),
) -> DocumentListResponse:
    return rag.list_documents(category=category)


@router.get("/documents/{doc_id}", response_model=DocumentDetail, summary="查看某篇文档的全部切片")
def get_document(doc_id: str, rag: RagDep) -> DocumentDetail:
    return rag.get_document(doc_id)


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse, summary="删除文档及其全部切片")
def delete_document(doc_id: str, rag: RagDep) -> DeleteDocumentResponse:
    return rag.delete_document(doc_id)


@router.post("/ask", response_model=AskResponse, summary="RAG 问答：混合检索 + Prompt 构建 + LLM（可选）")
def ask(payload: AskRequest, rag: RagDep) -> AskResponse:
    """
    - mode=dense / bm25 / hybrid：控制召回策略，默认 hybrid（RRF 融合）；
    - category / source：在指定范围内检索；
    - 未配置 LLM_API_KEY 时自动降级为 retrieval_only 检索摘要，仍可学习检索与 Prompt 组装；
    - 返回 contexts、search_meta 与 prompt，方便观察 RAG 的中间结果。
    """
    return rag.ask(payload)
