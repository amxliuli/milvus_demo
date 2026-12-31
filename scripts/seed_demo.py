"""
文件说明：独立脚本：导入内置示例文档（不启动 FastAPI 也能初始化 Milvus 数据）。
时间：2026-12-31
作者：amx
版本：0.1.0

用法：
    uv run python -m scripts.seed_demo
脚本读取 .env / 环境变量中的 MILVUS_URI、COLLECTION_NAME、EMBEDDING_* 等配置，
并复用应用层的 MilvusService / RagService，与 HTTP 接口入库效果完全一致。
"""

from __future__ import annotations

from loguru import logger

from app.core.config import Settings
from app.core.logging import setup_logging
from app.services.embedding import build_embedding_provider
from app.services.llm import LLMService
from app.services.milvus_service import MilvusService
from app.services.rag_service import RagService


def main() -> None:
    settings = Settings()
    setup_logging(settings)
    settings.ensure_local_dirs()

    logger.info(
        "开始导入示例数据 mode={} uri={} collection={} embedding={} dim={}",
        settings.milvus_mode,
        settings.safe_milvus_uri,
        settings.collection_name,
        settings.embedding_provider,
        settings.embedding_dim,
    )

    embedding = build_embedding_provider(settings)
    milvus = MilvusService(settings, embedding)
    rag = RagService(settings, milvus, embedding, LLMService(settings))
    try:
        created = milvus.ensure_collection(settings.collection_name)
        logger.info("集合 {} {}", settings.collection_name, "已新建" if created else "已存在")

        result = rag.seed_demo()
        logger.info("示例文档导入完成：共 {} 篇文档，{} 个切片", result.seeded_documents, result.total_chunks)
        for document in result.documents:
            logger.info(
                "  - doc_id={:<24} source={:<26} chunks={} replaced={}",
                document.doc_id,
                document.source,
                document.chunk_count,
                document.replaced_chunks,
            )
        logger.info("下一步：uv run uvicorn app.main:app --reload，然后打开 http://127.0.0.1:8000/docs 开始学习")
    finally:
        rag.close()
        embedding.close()
        milvus.close()


if __name__ == "__main__":
    main()
