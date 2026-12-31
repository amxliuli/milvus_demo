"""
文件说明：应用配置中心，基于 pydantic-settings 从环境变量与 .env 读取配置。
时间：2026-12-31
作者：amx
版本：0.1.0

学习要点：
1. 所有可变配置集中在 Settings 中，通过依赖注入传给服务，避免散落全局变量。
2. MILVUS_URI 支持两种模式：
   - 本地文件路径（如 ./data/milvus_demo.db）：使用 Milvus Lite，无需 Docker；
   - http://host:19530：连接 Milvus Standalone / 集群，可完整体验分区、别名等特性。
3. EMBEDDING_PROVIDER=hash 时使用零依赖的哈希词袋向量，便于离线学习；
   接入真实模型时改为 openai_compatible，并保证 EMBEDDING_DIM 与模型输出维度一致。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置模型。环境变量名与字段名大小写不敏感，例如 MILVUS_URI -> milvus_uri。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,  # 允许直接用字段名 milvus_uri=... 构造（测试与脚本常用）
    )

    # ===== 应用 =====
    app_name: str = "Milvus RAG Learning Demo"
    app_version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    log_dir: str = "logs"
    log_to_file: bool = True
    log_rotation: str = "10 MB"
    log_retention: str = "7 days"

    # ===== Milvus =====
    # validation_alias 同时兼容 MILVUS_URI 与 MILVUS_LOCAL_URI：
    # 后者用于规避 pymilvus 在 import 时把本地路径形式的 MILVUS_URI 当成 ORM 远程地址解析的问题，
    # 详见 app/__init__.py 的说明；.env 文件与网络地址形式的 MILVUS_URI 均照常工作。
    milvus_uri: str = Field(
        default="./data/milvus_demo.db",
        validation_alias=AliasChoices("MILVUS_URI", "MILVUS_LOCAL_URI"),
        description="Milvus 地址：本地文件路径使用 Milvus Lite，http://host:19530 使用远程服务",
    )
    milvus_token: str = ""
    milvus_db_name: str = ""
    collection_name: str = "knowledge_chunks"
    auto_create_collection: bool = True
    default_metric_type: Literal["COSINE", "IP", "L2"] = "COSINE"
    default_index_type: str = "AUTOINDEX"
    bm25_analyzer: Literal["standard", "english", "chinese"] = "chinese"

    # ===== Embedding =====
    embedding_provider: Literal["hash", "openai_compatible"] = "hash"
    embedding_dim: int = Field(default=256, ge=8, le=4096)
    embedding_model: str = "text-embedding-3-small"
    embedding_api_base: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_batch_size: int = Field(default=32, ge=1, le=2048)
    embedding_timeout: float = Field(default=30.0, gt=0)
    embedding_send_dimensions: bool = False

    # ===== RAG =====
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=80, ge=0, le=1000)
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_candidate_k: int = Field(default=12, ge=1, le=100)
    rag_max_context_chars: int = Field(default=4000, ge=200, le=50000)

    # ===== LLM（OpenAI 兼容接口，可选） =====
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = Field(default=60.0, gt=0)
    llm_temperature: float = Field(default=0.2, ge=0, le=2)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        allowed = {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}
        normalized = value.upper()
        if normalized not in allowed:
            raise ValueError(f"LOG_LEVEL 必须是 {sorted(allowed)} 之一")
        return normalized

    @field_validator("milvus_uri")
    @classmethod
    def normalize_milvus_uri(cls, value: str) -> str:
        stripped = value.strip()
        # 仅展开 ~ 开头的本地路径；保留 "./data/..." 这类相对路径形式，便于日志与 .env 对照
        if stripped.startswith("~"):
            return str(Path(stripped).expanduser())
        return stripped

    @field_validator("collection_name")
    @classmethod
    def validate_collection_name(cls, value: str) -> str:
        if not (value and (value[0].isalpha() or value[0] == "_")):
            raise ValueError("COLLECTION_NAME 必须以字母或下划线开头")
        if not all(ch.isalnum() or ch == "_" for ch in value):
            raise ValueError("COLLECTION_NAME 只能包含字母、数字和下划线")
        if len(value) > 255:
            raise ValueError("COLLECTION_NAME 长度不能超过 255")
        return value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        if self.rag_candidate_k < self.rag_top_k:
            raise ValueError("RAG_CANDIDATE_K 必须大于或等于 RAG_TOP_K")
        return self

    @property
    def is_milvus_lite(self) -> bool:
        """URI 不是网络地址时，pymilvus 会以 Milvus Lite 本地模式启动。"""
        uri = self.milvus_uri.strip().lower()
        return not uri.startswith(("http://", "https://", "tcp://", "grpc://", "unix:"))

    @property
    def milvus_mode(self) -> str:
        return "milvus_lite" if self.is_milvus_lite else "standalone_or_cluster"

    @property
    def embedding_model_name(self) -> str:
        """展示用的模型标识：hash 模式没有真实模型，按向量维度命名。"""
        if self.embedding_provider == "hash":
            return f"hash-bow-{self.embedding_dim}"
        return self.embedding_model

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def safe_milvus_uri(self) -> str:
        """日志中展示的 URI，避免未来 URI 携带账号密码时泄露敏感信息。"""
        uri = self.milvus_uri
        if "@" in uri and "://" in uri:
            scheme, rest = uri.split("://", 1)
            return f"{scheme}://***@{rest.split('@', 1)[-1]}"
        return uri

    def ensure_local_dirs(self) -> None:
        """创建日志目录与 Milvus Lite 数据文件所在目录。"""
        if self.log_to_file:
            Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        if self.is_milvus_lite:
            Path(self.milvus_uri).expanduser().parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """进程级缓存的配置实例；测试中可直接构造 Settings(...) 覆盖默认值。"""
    return Settings()
