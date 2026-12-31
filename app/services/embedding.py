"""
文件说明：Embedding 提供者抽象与两种实现（离线 hash / OpenAI 兼容接口）。
时间：2026-12-31
作者：amx
版本：0.1.0

学习要点：
1. Milvus 只负责存储与检索向量，向量由外部模型生成；Demo 用统一的 EmbeddingProvider 抽象隔离差异。
2. hash 实现：特征哈希（Feature Hashing）+ 词袋 + L2 归一化。零依赖、确定性、可离线运行，
   但只具备“词面匹配”能力，不理解同义词，仅用于学习 Milvus 与跑通 RAG 流程。
3. openai_compatible 实现：调用任何兼容 OpenAI /embeddings 的服务（OpenAI、DeepSeek、Ollama、vLLM 等）。
   切换模型后务必同步修改 EMBEDDING_DIM 并重建集合，因为 Milvus 集合的向量维度不可更改。
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter

import httpx
import numpy as np

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


class EmbeddingProvider(ABC):
    """Embedding 提供者接口：所有实现都接收文本列表并返回等长、等维的浮点向量列表。"""

    name: str
    model: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """将多段文本编码为向量（用于写入 Milvus）。"""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """将查询文本编码为向量（用于向量检索）。"""

    @abstractmethod
    def close(self) -> None:
        """释放提供者占用的资源。"""


class HashEmbedding(EmbeddingProvider):
    """离线哈希词袋向量：英文按单词 + 词干近似，中文按单字 + 二元组（Bigram）。"""

    name = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model = f"hash-bow-{dim}"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        lowered = text.lower()
        tokens: list[str] = []

        # 英文/数字：补充简单词干近似，缓解 indexes/index、vectors/vector 这类词形差异
        for word in _WORD_RE.findall(lowered):
            tokens.append(word)
            if word.endswith("ies") and len(word) > 4:
                tokens.append(word[:-3] + "y")
            elif word.endswith("es") and len(word) > 4:
                tokens.append(word[:-2])
                tokens.append(word[:-1])
            elif word.endswith("s") and len(word) > 3:
                tokens.append(word[:-1])
            if len(word) > 5:
                tokens.append(word[:5])

        # 中文：单字 + 相邻二元组，无需 jieba 也能获得基础的中文匹配能力
        for run in _CJK_RE.findall(lowered):
            tokens.extend(run)
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        return tokens

    def _embed_one(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        counts = Counter(self._tokenize(text))
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8, person=b"amx-embed").digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            # 次线性词频，避免长文本中高频词过度主导
            vector[index] += sign * (1.0 + math.log(count))

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.astype(float).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def close(self) -> None:
        # 纯本地计算，无外部连接需要释放
        return None


class OpenAICompatibleEmbedding(EmbeddingProvider):
    """调用 OpenAI 兼容的 /embeddings 接口，按 embedding_batch_size 分批请求。"""

    name = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self._api_base = settings.embedding_api_base.rstrip("/")
        self._api_key = settings.embedding_api_key.strip()
        self._batch_size = settings.embedding_batch_size
        self._send_dimensions = settings.embedding_send_dimensions
        self._client = httpx.Client(timeout=settings.embedding_timeout)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, object] = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        # text-embedding-3-* 支持通过 dimensions 截断维度；不兼容的服务请关闭该配置
        if self._send_dimensions:
            payload["dimensions"] = self.dim

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            response = self._client.post(f"{self._api_base}/embeddings", headers=headers, json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:500]
            raise ExternalServiceError(
                f"Embedding 服务返回 HTTP {exc.response.status_code}: {body}",
                code="embedding_error",
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"无法连接 Embedding 服务: {exc}", code="embedding_error") from exc

        try:
            data = response.json()["data"]
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            vectors = [item["embedding"] for item in ordered]
        except (ValueError, KeyError, TypeError) as exc:
            raise ExternalServiceError(
                "Embedding 服务响应不符合 OpenAI /embeddings 格式",
                code="embedding_error",
            ) from exc

        if len(vectors) != len(texts):
            raise ExternalServiceError(
                f"Embedding 返回条数 {len(vectors)} 与输入条数 {len(texts)} 不一致",
                code="embedding_error",
            )
        for vector in vectors:
            if len(vector) != self.dim:
                raise ExternalServiceError(
                    f"Embedding 返回维度 {len(vector)} 与 EMBEDDING_DIM={self.dim} 不一致，"
                    "请修改 EMBEDDING_DIM（或开启 EMBEDDING_SEND_DIMENSIONS）后重建集合",
                    code="embedding_dim_mismatch",
                )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def close(self) -> None:
        self._client.close()


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """根据配置创建 Embedding 提供者。"""
    if settings.embedding_provider == "openai_compatible":
        return OpenAICompatibleEmbedding(settings)
    return HashEmbedding(dim=settings.embedding_dim)
