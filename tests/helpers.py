"""
文件说明：测试公共辅助：构造隔离的测试配置，避免读写开发环境的 .env 与数据文件。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import Settings


def make_settings(db_path: Path, **overrides: Any) -> Settings:
    """为每个测试创建独立的 Milvus Lite 数据库与配置。"""
    defaults: dict[str, Any] = {
        "_env_file": None,  # 测试不受本地 .env 影响
        "milvus_uri": str(db_path),
        "log_to_file": False,
        "log_level": "WARNING",
        "collection_name": "test_chunks",
        "embedding_dim": 64,
        "rag_top_k": 3,
        "rag_candidate_k": 8,
        "chunk_size": 500,
        "chunk_overlap": 80,
        "llm_api_key": "",
        "auto_create_collection": True,
        "default_metric_type": "COSINE",
        "default_index_type": "AUTOINDEX",
    }
    defaults.update(overrides)
    return Settings(**defaults)
