"""
文件说明：Milvus 核心服务层，封装集合、索引、写入、查询、检索、分区、别名等教学接口。
时间：2026-12-31
作者：amx
版本：0.1.0

设计说明：
1. 统一使用 pymilvus 2.5.x 的 MilvusClient（高层客户端），一个方法对应一个 Milvus 核心概念；
2. 所有对 MilvusClient 的调用都在 RLock 内完成，避免多线程下共享连接带来的并发问题；
   Embedding 网络调用放在锁外，避免阻塞其他请求；
3. Milvus Lite 与 Standalone 的差异（分区、别名、部分索引类型、压缩等）不做硬编码拦截，
   而是调用后把 Milvus 返回的错误翻译成清晰的业务异常（501/400），方便在 Swagger 中直接观察。
"""

from __future__ import annotations

import re
import threading
import time
import uuid
import warnings
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any

import grpc
import pymilvus
from loguru import logger
from pymilvus import AnnSearchRequest, MilvusClient, MilvusException, RRFRanker, WeightedRanker

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    BadRequestError,
    ConflictError,
    ExternalServiceError,
    FeatureNotSupportedError,
    NotFoundError,
)
from app.db.schema import (
    CATEGORY_FIELD,
    CHUNK_INDEX_FIELD,
    CREATED_AT_FIELD,
    DEFAULT_SCALAR_FIELDS,
    DENSE_FIELD,
    DOC_ID_FIELD,
    LITE_DENSE_INDEX_TYPES,
    META_FIELD,
    PK_FIELD,
    RESERVED_FIELDS,
    SCALAR_OUTPUT_FIELDS,
    SOURCE_FIELD,
    SPARSE_FIELD,
    STANDALONE_DENSE_INDEX_TYPES,
    SUPPORTED_CONSISTENCY_LEVELS,
    SUPPORTED_METRICS,
    TAGS_FIELD,
    TEXT_FIELD,
    VECTOR_FIELDS,
    build_collection_schema,
    build_index_params,
    build_single_index_params,
    default_dense_index_params,
)
from app.services.embedding import EmbeddingProvider

# milvus-lite 2.5.1 内部仍使用 pkg_resources，setuptools>=81 已移除它；这里屏蔽弃用警告
# 放在所有 import 之后、MilvusClient 实例化之前即可生效（milvus_lite 在连接时才被导入）
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

MILVUS_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,254}$")
CONSISTENCY_NAME_MAP = {0: "Strong", 1: "Session", 2: "Bounded", 3: "Eventually"}
INSERT_BATCH_SIZE = 64
LITE_UNSUPPORTED_HINT = (
    "Milvus Lite 定位为本地轻量体验，不支持分区、别名、副本、压缩等集群能力；"
    "请执行 `docker compose up -d` 启动 Standalone，并把 MILVUS_URI 改为 http://localhost:19530。"
)


def to_plain(value: Any) -> Any:
    """
    把 pymilvus 返回值转换为可 JSON 序列化的 Python 原生类型。
    pymilvus 2.5 在 Milvus Lite 下会把 ARRAY 字段返回为 protobuf RepeatedScalarContainer，
    直接交给 FastAPI 序列化会报 PydanticSerializationError，因此统一递归归一化。
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    try:
        return [to_plain(item) for item in value]
    except TypeError:
        return str(value)


def validate_milvus_name(value: str, label: str = "名称") -> str:
    """校验集合 / 分区 / 别名名称，符合 Milvus 命名规则。"""
    if not MILVUS_NAME_RE.fullmatch(value or ""):
        raise BadRequestError(f"{label} {value!r} 不合法：必须以字母或下划线开头，只能包含字母、数字、下划线，长度 1~255")
    return value


def _is_unimplemented(exc: BaseException) -> bool:
    """判断异常是否来自服务端未实现的 RPC（Milvus Lite 常见返回）。"""
    if "UNIMPLEMENTED" in str(exc).upper():
        return True
    if isinstance(exc, grpc.RpcError):
        try:
            return exc.code() == grpc.StatusCode.UNIMPLEMENTED
        except Exception:  # pragma: no cover - 极端情况下的 gRPC 异常对象
            return False
    return False


def translate_milvus_error(exc: BaseException, action: str) -> AppError:
    """把 pymilvus / gRPC 异常翻译成带教学提示的 AppError。"""
    if isinstance(exc, AppError):
        return exc

    if _is_unimplemented(exc):
        return FeatureNotSupportedError(f"当前 Milvus 部署不支持「{action}」。{LITE_UNSUPPORTED_HINT}")

    if isinstance(exc, MilvusException):
        message = getattr(exc, "message", None) or str(exc)
        code = getattr(exc, "code", None)
        lowered = message.lower()

        if "index not found" in lowered:
            return BadRequestError(
                f"{action} 失败：{message}。集合可能尚未创建索引或尚未 load，请先创建索引并加载集合。",
                code="milvus_error",
                details={"milvus_code": code},
            )
        if "not loaded" in lowered or "not load" in lowered:
            return BadRequestError(
                f"{action} 失败：{message}。集合当前处于 released 状态，请先调用 POST /api/v1/collections/{{collection_name}}/load。",
                code="collection_not_loaded",
                details={"milvus_code": code},
            )
        if "local mode only support" in lowered:
            return BadRequestError(
                f"{action} 失败：{message}。Milvus Lite 仅支持 AUTOINDEX / FLAT / IVF_FLAT 索引；"
                "请改用 AUTOINDEX，或启动 Standalone 版体验 HNSW / IVF_SQ8 等索引。",
                code="milvus_error",
                details={"milvus_code": code},
            )
        if "dimension" in lowered and "expect" in lowered:
            return BadRequestError(
                f"{action} 失败：{message}。请检查 EMBEDDING_DIM 与集合 dense 字段维度是否一致。",
                code="milvus_error",
                details={"milvus_code": code},
            )
        return BadRequestError(
            f"{action} 失败：{message}",
            code="milvus_error",
            details={"milvus_code": code},
        )

    if isinstance(exc, grpc.RpcError):
        try:
            status_code = exc.code()
        except Exception:  # pragma: no cover
            status_code = None
        details = exc.details() if hasattr(exc, "details") else str(exc)
        if status_code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
            return ExternalServiceError(
                f"{action} 失败：无法连接 Milvus 服务（{details or status_code}）。"
                "请确认 Milvus 已启动，或把 MILVUS_URI 改回本地 Lite 文件路径。",
                code="milvus_unavailable",
                status_code=503,
            )
        return BadRequestError(f"{action} 失败：{details or exc}", code="milvus_error")

    return AppError(f"{action} 失败：{exc}", code="milvus_error", status_code=500)


class MilvusService:
    """Milvus 操作门面：一个方法讲解一个知识点，API 层只做参数校验与编排。"""

    def __init__(self, settings: Settings, embedding: EmbeddingProvider) -> None:
        self.settings = settings
        self.embedding = embedding
        self._lock = threading.RLock()
        settings.ensure_local_dirs()

        connect_kwargs: dict[str, Any] = {"uri": settings.milvus_uri}
        if settings.milvus_token:
            connect_kwargs["token"] = settings.milvus_token
        if settings.milvus_db_name:
            connect_kwargs["db_name"] = settings.milvus_db_name

        try:
            self.client = MilvusClient(**connect_kwargs)
        except Exception as exc:
            logger.error("连接 Milvus 失败 uri={} error={}", settings.safe_milvus_uri, exc)
            raise translate_milvus_error(exc, "连接 Milvus") from exc

        logger.info(
            "MilvusClient 初始化完成 mode={} uri={} embedding={}({}) dim={}",
            settings.milvus_mode,
            settings.safe_milvus_uri,
            embedding.name,
            embedding.model,
            embedding.dim,
        )

    # ------------------------------------------------------------------ #
    # 底层工具
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
                logger.info("MilvusClient 已关闭")
            except Exception as exc:  # pragma: no cover - 关闭失败不影响进程退出
                logger.warning("关闭 MilvusClient 时出现异常: {}", exc)

    def _call(self, action: str, func: Any, *args: Any, **kwargs: Any) -> Any:
        """统一执行 MilvusClient 调用并翻译异常（调用方需已持有锁）。"""
        try:
            return func(*args, **kwargs)
        except AppError:
            raise
        except Exception as exc:
            logger.warning("Milvus 操作「{}」失败: {}", action, exc)
            raise translate_milvus_error(exc, action) from exc

    def _has_collection_locked(self, collection_name: str) -> bool:
        return bool(self._call("检查集合是否存在", self.client.has_collection, collection_name))

    def _require_collection_locked(self, collection_name: str) -> None:
        if not self._has_collection_locked(collection_name):
            raise NotFoundError(
                f"集合 {collection_name!r} 不存在，请先调用 POST /api/v1/collections 创建",
                code="collection_not_found",
            )

    def _describe_fields_locked(self, collection_name: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        desc = self._call("查看集合结构", self.client.describe_collection, collection_name)
        fields = {field["name"]: field for field in desc.get("fields", [])}
        return desc, fields

    def _list_indexes_locked(self, collection_name: str) -> list[dict[str, Any]]:
        names = self._call("列出索引", self.client.list_indexes, collection_name)
        indexes: list[dict[str, Any]] = []
        for name in names:
            info = self._call("查看索引详情", self.client.describe_index, collection_name, name)
            normalized = dict(info)
            normalized["index_name"] = info.get("index_name", name)
            indexes.append(normalized)
        return indexes

    def _resolve_output_fields_locked(
        self,
        collection_name: str,
        requested: list[str] | None,
        fields: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """校验并补全 output_fields：禁止直接返回向量字段，默认返回全部标量字段。"""
        if fields is None:
            _, fields = self._describe_fields_locked(collection_name)

        default_fields = [name for name in DEFAULT_SCALAR_FIELDS if name in fields]
        if requested is None or requested == ["*"]:
            return default_fields
        if not requested:
            return default_fields

        resolved: list[str] = []
        for field_name in requested:
            if field_name in VECTOR_FIELDS:
                raise BadRequestError(
                    f"output_fields 不支持返回向量字段 {field_name!r}；向量只用于计算相似度，"
                    "可返回 text、meta、category 等标量字段。"
                )
            if field_name and field_name not in resolved:
                resolved.append(field_name)
        return resolved or default_fields

    def _query_call(self, action: str, func: Any, *args: Any, **kwargs: Any) -> list[Any]:
        """
        执行 query / get / iterator 类调用。
        Milvus Lite 2.5.1 在结果集为空时，对包含 ARRAY / JSON 字段的查询可能抛出
        "Unsupported data type: 0"，这里将其兼容为空列表；其他错误照常抛出。
        """
        try:
            return list(self._call(action, func, *args, **kwargs) or [])
        except AppError as exc:
            if "Unsupported data type: 0" in exc.message:
                logger.debug("Milvus Lite 空结果集兼容处理（{}）：按空列表返回", action)
                return []
            raise

    def _get_index_for_field_locked(self, collection_name: str, field_name: str) -> dict[str, Any]:
        for index in self._list_indexes_locked(collection_name):
            if index.get("field_name") == field_name:
                return index
        if field_name == SPARSE_FIELD:
            raise BadRequestError(
                "sparse 字段上没有 BM25 索引；请确认创建集合时 enable_bm25=true，或手动为 sparse 创建 SPARSE_INVERTED_INDEX。"
            )
        raise BadRequestError(
            f"字段 {field_name!r} 上没有向量索引，无法检索。请先调用索引创建接口并 load 集合。"
        )

    def _dense_search_params_locked(
        self,
        collection_name: str,
        *,
        ef: int | None = None,
        nprobe: int | None = None,
        radius: float | None = None,
        range_filter: float | None = None,
    ) -> tuple[dict[str, Any], str]:
        """根据 dense 字段实际索引类型组装 search_params，并返回 (search_params, score_type)。"""
        index_info = self._get_index_for_field_locked(collection_name, DENSE_FIELD)
        metric_type = str(index_info.get("metric_type", "COSINE")).upper()
        index_type = str(index_info.get("index_type", "AUTOINDEX")).upper()

        params: dict[str, Any] = {}
        if index_type == "HNSW":
            params["ef"] = ef or 64
        elif index_type in {"IVF_FLAT", "IVF_SQ8", "IVF_PQ", "SCANN", "DISKANN"}:
            params["nprobe"] = nprobe or 16
        # AUTOINDEX / FLAT 没有额外搜索参数；显式传入的 ef/nprobe 会被忽略

        if radius is not None or range_filter is not None:
            if radius is None or range_filter is None:
                raise BadRequestError("范围检索必须同时提供 radius 与 range_filter")
            params["radius"] = float(radius)
            params["range_filter"] = float(range_filter)

        search_params: dict[str, Any] = {"metric_type": metric_type}
        if params:
            search_params["params"] = params
        return search_params, metric_type.lower()

    def _format_hits(self, raw_hits: list[list[dict[str, Any]]], score_type: str) -> list[dict[str, Any]]:
        """把 Milvus 原始命中结果整理为统一的 SearchHit 结构。"""
        hits = raw_hits[0] if raw_hits else []
        results: list[dict[str, Any]] = []
        for hit in hits:
            entity = dict(hit.get("entity") or {})
            entity.pop(PK_FIELD, None)
            item: dict[str, Any] = {
                "id": str(hit.get("id")),
                "score": float(hit.get("distance", 0.0)),
                "score_type": score_type,
            }
            extra: dict[str, Any] = {}
            for key, value in entity.items():
                if key in SCALAR_OUTPUT_FIELDS:
                    item[key] = to_plain(value)
                else:
                    extra[key] = to_plain(value)
            item["extra"] = extra
            results.append(item)
        return results

    def _build_rows_locked(
        self,
        collection_name: str,
        records: list[dict[str, Any]],
        vectors: list[list[float]],
        *,
        require_id: bool,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """把业务记录 + 向量组装成 Milvus 行数据，返回 (rows, ids)。"""
        desc, fields = self._describe_fields_locked(collection_name)
        dynamic_enabled = bool(desc.get("enable_dynamic_field", False))
        dense_field = fields.get(DENSE_FIELD)
        if dense_field is None:
            raise BadRequestError("集合缺少 dense 字段：本 Demo 的写入接口只适用于通过 /collections 创建的标准 Schema")

        dimension = int(dense_field.get("params", {}).get("dim", 0) or 0)
        now = int(time.time())
        rows: list[dict[str, Any]] = []
        ids: list[str] = []

        for index, record in enumerate(records):
            text = record.get("text", "")
            if not isinstance(text, str) or not text.strip():
                raise BadRequestError(f"第 {index + 1} 条记录缺少非空 text")

            record_id = record.get("id")
            if require_id and not record_id:
                raise BadRequestError("upsert 必须显式提供主键 id（Milvus 依据主键判断覆盖还是新增）")

            doc_id = record.get("doc_id") or f"manual-{uuid.uuid4().hex[:10]}"
            chunk_index = int(record.get("chunk_index") or 0)
            if not record_id:
                record_id = f"{doc_id}:{chunk_index}"
            record_id = str(record_id)
            if len(record_id) > 128:
                raise BadRequestError("主键 id 长度不能超过 128")
            if "/" in record_id or "\\" in record_id:
                raise BadRequestError("主键 id 不能包含 / 或 \\，否则无法通过 REST 路径参数访问")

            vector = vectors[index]
            if len(vector) != dimension:
                raise BadRequestError(
                    f"向量维度 {len(vector)} 与集合 dense 字段维度 {dimension} 不一致，"
                    "请确认 EMBEDDING_DIM 与集合创建时使用的维度相同"
                )

            row: dict[str, Any] = {
                PK_FIELD: record_id,
                DOC_ID_FIELD: str(doc_id),
                CHUNK_INDEX_FIELD: chunk_index,
                TEXT_FIELD: text,
                SOURCE_FIELD: record.get("source") or "manual",
                CATEGORY_FIELD: record.get("category") or "general",
                TAGS_FIELD: list(record.get("tags") or []),
                META_FIELD: dict(record.get("meta") or {}),
                CREATED_AT_FIELD: int(record.get("created_at") or now),
                DENSE_FIELD: vector,
            }

            extra = record.get("extra") or {}
            if extra:
                if not dynamic_enabled:
                    raise BadRequestError("集合未开启 enable_dynamic_field，不能写入 Schema 之外的动态字段")
                for key, value in extra.items():
                    if key in RESERVED_FIELDS or str(key).startswith("$"):
                        raise BadRequestError(f"动态字段名 {key!r} 是保留字段，不能使用")
                    row[str(key)] = value

            rows.append(row)
            ids.append(record_id)

        return rows, ids

    # ------------------------------------------------------------------ #
    # 连接信息 / 健康检查
    # ------------------------------------------------------------------ #
    def get_info(self) -> dict[str, Any]:
        """返回 Milvus 连接信息与能力矩阵，便于了解 Lite 与 Standalone 的差异。"""
        is_lite = self.settings.is_milvus_lite
        if is_lite:
            try:
                lite_version = package_version("milvus-lite")
            except PackageNotFoundError:  # pragma: no cover
                lite_version = "unknown"
            server_version = f"milvus-lite {lite_version}"
        else:
            with self._lock:
                server_version = str(self._call("获取 Milvus 服务版本", self.client.get_server_version))

        return {
            "mode": self.settings.milvus_mode,
            "uri": self.settings.safe_milvus_uri,
            "server_version": server_version,
            "pymilvus_version": pymilvus.__version__,
            "milvus_lite": is_lite,
            "embedding": {
                "provider": self.embedding.name,
                "model": self.embedding.model,
                "dim": self.embedding.dim,
                "note": "hash 为离线学习用词袋向量；生产请切换 openai_compatible 使用真实 Embedding 模型",
            },
            "llm": {
                "configured": self.settings.llm_configured,
                "model": self.settings.llm_model,
                "api_base": self.settings.llm_api_base,
            },
            "default_collection": self.settings.collection_name,
            "supported_metrics": list(SUPPORTED_METRICS),
            "supported_consistency_levels": list(SUPPORTED_CONSISTENCY_LEVELS),
            "supported_dense_index_types": list(LITE_DENSE_INDEX_TYPES if is_lite else STANDALONE_DENSE_INDEX_TYPES),
            "capabilities": {
                "collections_and_schema": "supported",
                "dense_vector_search": "supported",
                "bm25_full_text_search": "supported",
                "hybrid_search": "supported",
                "range_search": "supported",
                "query_iterator": "supported",
                "partitions": "not_supported_on_lite" if is_lite else "supported",
                "aliases": "not_supported_on_lite" if is_lite else "supported",
                "compact": "limited_on_lite" if is_lite else "supported",
            },
            "lite_notes": (
                "当前使用本地 Milvus Lite：无需 Docker，数据保存在单个文件中；"
                "分区 / 别名 / HNSW / IVF_SQ8 等能力请用 docker-compose.yml 启动 Standalone 体验。"
                if is_lite
                else "当前连接远程 Milvus Standalone / 集群，可使用分区、别名等完整能力。"
            ),
        }

    def health(self) -> dict[str, Any]:
        """检查 Milvus 连通性、默认集合状态与行数。"""
        with self._lock:
            collections = self._call("列出集合", self.client.list_collections)
            collection_name = self.settings.collection_name
            exists = collection_name in collections
            row_count: int | None = None
            load_state: str | None = None
            if exists:
                stats = self._call("获取集合统计", self.client.get_collection_stats, collection_name)
                row_count = int(stats.get("row_count", 0))
                state = self._call("获取加载状态", self.client.get_load_state, collection_name)
                state_obj = state.get("state") if isinstance(state, dict) else state
                load_state = getattr(state_obj, "name", str(state_obj).split(".")[-1])

        return {
            "status": "ok",
            "collections_count": len(collections),
            "default_collection": collection_name,
            "default_collection_exists": exists,
            "default_collection_rows": row_count,
            "default_collection_load_state": load_state,
        }

    # ------------------------------------------------------------------ #
    # 集合（Collection）生命周期
    # ------------------------------------------------------------------ #
    def list_collections(self) -> list[str]:
        with self._lock:
            return sorted(self._call("列出集合", self.client.list_collections))

    def create_collection(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        metric_type: str | None = None,
        dense_index_type: str | None = None,
        consistency_level: str = "Strong",
        enable_bm25: bool = True,
        bm25_analyzer: str | None = None,
    ) -> dict[str, Any]:
        """按 Demo 标准 Schema 创建集合并建索引、加载到内存。"""
        collection_name = validate_milvus_name(name or self.settings.collection_name, "集合名称")
        metric_type = (metric_type or self.settings.default_metric_type).upper()
        dense_index_type = (dense_index_type or self.settings.default_index_type).upper()
        bm25_analyzer = bm25_analyzer or self.settings.bm25_analyzer

        if metric_type not in SUPPORTED_METRICS:
            raise BadRequestError(f"metric_type 必须是 {SUPPORTED_METRICS} 之一")
        if consistency_level not in SUPPORTED_CONSISTENCY_LEVELS:
            raise BadRequestError(f"consistency_level 必须是 {SUPPORTED_CONSISTENCY_LEVELS} 之一")
        if dense_index_type not in STANDALONE_DENSE_INDEX_TYPES:
            raise BadRequestError(
                f"不支持的索引类型 {dense_index_type}，可选值：{list(STANDALONE_DENSE_INDEX_TYPES)}"
            )

        schema = build_collection_schema(
            embedding_dim=self.embedding.dim,
            enable_bm25=enable_bm25,
            bm25_analyzer=bm25_analyzer,
            description=description or "Milvus 学习 Demo 的知识切片集合",
        )
        index_params = build_index_params(
            dense_index_type=dense_index_type,
            metric_type=metric_type,
            enable_bm25=enable_bm25,
        )

        with self._lock:
            if self._has_collection_locked(collection_name):
                raise ConflictError(f"集合 {collection_name!r} 已存在", code="collection_exists")

            created = False
            try:
                # 第 1 步：仅创建 Schema（此时还没有索引，集合不可检索）
                self._call(
                    "创建集合",
                    self.client.create_collection,
                    collection_name=collection_name,
                    schema=schema,
                    consistency_level=consistency_level,
                )
                created = True
                # 第 2 步：创建向量索引（Milvus 的向量字段必须有索引才能做 ANN 检索）
                self._call("创建索引", self.client.create_index, collection_name, index_params)
                # 第 3 步：load 集合到查询节点内存（不 load 无法 search / query）
                self._call("加载集合", self.client.load_collection, collection_name)
            except Exception:
                if created:
                    try:
                        self.client.drop_collection(collection_name)
                        logger.warning("创建集合失败，已回滚删除 {}", collection_name)
                    except Exception as rollback_exc:  # pragma: no cover
                        logger.error("回滚删除集合 {} 失败: {}", collection_name, rollback_exc)
                raise

        logger.info(
            "集合创建成功 name={} metric={} index={} bm25={}({}) dim={}",
            collection_name,
            metric_type,
            dense_index_type,
            enable_bm25,
            bm25_analyzer,
            self.embedding.dim,
        )
        return self.describe_collection(collection_name)

    def ensure_collection(self, name: str | None = None) -> bool:
        """确保默认集合存在，返回 True 表示本次新建；应用启动与 RAG 入库前调用。"""
        collection_name = validate_milvus_name(name or self.settings.collection_name, "集合名称")
        with self._lock:
            if self._has_collection_locked(collection_name):
                return False
        try:
            self.create_collection(collection_name)
            return True
        except ConflictError:
            return False

    def describe_collection(self, collection_name: str) -> dict[str, Any]:
        """查看集合结构、字段、索引、加载状态与统计信息。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            desc, fields = self._describe_fields_locked(collection_name)

            formatted_fields: list[dict[str, Any]] = []
            for field in desc.get("fields", []):
                dtype = field.get("type")
                item: dict[str, Any] = {
                    "name": field["name"],
                    "type": getattr(dtype, "name", str(dtype).split(".")[-1]),
                    "description": field.get("description", ""),
                    "params": field.get("params", {}),
                }
                if field.get("is_primary"):
                    item["is_primary"] = True
                    item["auto_id"] = bool(field.get("auto_id", desc.get("auto_id", False)))
                if field.get("element_type") is not None:
                    element_type = field["element_type"]
                    item["element_type"] = getattr(element_type, "name", str(element_type).split(".")[-1])
                if field.get("is_function_output"):
                    item["is_function_output"] = True
                if field.get("nullable") is not None:
                    item["nullable"] = bool(field["nullable"])
                if field.get("default_value") is not None:
                    item["default_value"] = field["default_value"]
                formatted_fields.append(item)

            indexes = self._list_indexes_locked(collection_name)
            stats = self._call("获取集合统计", self.client.get_collection_stats, collection_name)
            state = self._call("获取加载状态", self.client.get_load_state, collection_name)
            state_obj = state.get("state") if isinstance(state, dict) else state
            load_state = getattr(state_obj, "name", str(state_obj).split(".")[-1])

            dimension = 0
            dense_field = fields.get(DENSE_FIELD)
            if dense_field:
                dimension = int(dense_field.get("params", {}).get("dim", 0) or 0)

            raw_consistency = desc.get("consistency_level")
            consistency_name = CONSISTENCY_NAME_MAP.get(raw_consistency, str(raw_consistency))

            functions: list[dict[str, Any]] = []
            for fn in desc.get("functions", []) or []:
                fn_type = getattr(fn, "function_type", None) or getattr(fn, "type", None)
                functions.append(
                    {
                        "name": getattr(fn, "name", str(fn)),
                        "type": getattr(fn_type, "name", str(fn_type).split(".")[-1]),
                        "input_field_names": list(getattr(fn, "input_field_names", []) or []),
                        "output_field_names": list(getattr(fn, "output_field_names", []) or []),
                    }
                )

            return {
                "collection_name": collection_name,
                "description": desc.get("description", ""),
                "auto_id": bool(desc.get("auto_id", False)),
                "enable_dynamic_field": bool(desc.get("enable_dynamic_field", False)),
                "consistency_level": consistency_name,
                "dimension": dimension,
                "bm25_enabled": SPARSE_FIELD in fields,
                "fields": formatted_fields,
                "functions": functions,
                "indexes": indexes,
                "stats": stats,
                "load_state": load_state,
                "num_partitions": desc.get("num_partitions", 0),
                "aliases": desc.get("aliases", []),
            }

    def drop_collection(self, collection_name: str) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("删除集合", self.client.drop_collection, collection_name)
        logger.info("集合已删除 name={}", collection_name)
        return {"collection_name": collection_name, "dropped": True}

    def load_collection(self, collection_name: str) -> dict[str, Any]:
        """把集合数据加载到查询节点内存。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("加载集合", self.client.load_collection, collection_name)
            state = self._call("获取加载状态", self.client.get_load_state, collection_name)
            state_obj = state.get("state") if isinstance(state, dict) else state
            load_state = getattr(state_obj, "name", str(state_obj).split(".")[-1])
        logger.info("集合已加载 name={} state={}", collection_name, load_state)
        return {"collection_name": collection_name, "action": "load", "load_state": load_state}

    def release_collection(self, collection_name: str) -> dict[str, Any]:
        """从内存释放集合（释放后不可检索，但数据仍保留在对象存储中）。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("释放集合", self.client.release_collection, collection_name)
            state = self._call("获取加载状态", self.client.get_load_state, collection_name)
            state_obj = state.get("state") if isinstance(state, dict) else state
            load_state = getattr(state_obj, "name", str(state_obj).split(".")[-1])
        logger.info("集合已释放 name={} state={}", collection_name, load_state)
        return {"collection_name": collection_name, "action": "release", "load_state": load_state}

    def flush_collection(self, collection_name: str) -> dict[str, Any]:
        """把内存中的增量数据持久化为 sealed segment（教学用；高频调用会影响吞吐）。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("刷新集合", self.client.flush, collection_name)
        logger.info("集合已 flush name={}", collection_name)
        return {"collection_name": collection_name, "flushed": True}

    def compact_collection(self, collection_name: str) -> dict[str, Any]:
        """触发手动压缩，合并小 segment 并清理已删除数据（Standalone 支持，Lite 受限）。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            job_id = self._call("压缩集合", self.client.compact, collection_name)
        logger.info("集合压缩任务已提交 name={} job_id={}", collection_name, job_id)
        return {"collection_name": collection_name, "compaction_job_id": job_id}

    # ------------------------------------------------------------------ #
    # 索引（Index）
    # ------------------------------------------------------------------ #
    def list_indexes(self, collection_name: str) -> list[dict[str, Any]]:
        with self._lock:
            self._require_collection_locked(collection_name)
            return self._list_indexes_locked(collection_name)

    def create_custom_index(
        self,
        collection_name: str,
        *,
        field_name: str,
        index_type: str | None = None,
        metric_type: str | None = None,
        index_name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        在已有字段上创建自定义索引（教学接口）。
        注意：Milvus 一个字段只支持一个索引，替换索引需先删除旧索引。
        """
        with self._lock:
            self._require_collection_locked(collection_name)
            _, fields = self._describe_fields_locked(collection_name)
            if field_name not in fields:
                raise BadRequestError(f"字段 {field_name!r} 不存在，可选字段：{sorted(fields)}")

            existing = [index for index in self._list_indexes_locked(collection_name) if index.get("field_name") == field_name]
            if existing:
                old = existing[0]
                raise ConflictError(
                    f"字段 {field_name!r} 已存在索引 {old.get('index_name')!r}（{old.get('index_type')} / {old.get('metric_type')}）。"
                    "Milvus 一个字段只支持一个索引，请先调用删除索引接口再创建新索引。",
                    code="index_already_exists",
                )

            final_params = params
            if field_name == SPARSE_FIELD:
                final_index_type = (index_type or "SPARSE_INVERTED_INDEX").upper()
                final_metric = (metric_type or "BM25").upper()
                final_name = index_name or "sparse_custom_idx"
                if final_index_type not in {"SPARSE_INVERTED_INDEX", "SPARSE_WAND"}:
                    raise BadRequestError("稀疏向量索引类型只支持 SPARSE_INVERTED_INDEX 或 SPARSE_WAND")
                if final_metric not in {"BM25", "IP"}:
                    raise BadRequestError("稀疏向量索引度量类型只支持 BM25 或 IP")
                if final_params is None:
                    final_params = {}
            elif field_name == DENSE_FIELD:
                final_index_type = (index_type or "AUTOINDEX").upper()
                final_metric = (metric_type or self.settings.default_metric_type).upper()
                final_name = index_name or f"dense_{final_index_type.lower()}_idx"
                if final_index_type not in STANDALONE_DENSE_INDEX_TYPES:
                    raise BadRequestError(
                        f"不支持的索引类型 {final_index_type}，可选值：{list(STANDALONE_DENSE_INDEX_TYPES)}"
                    )
                if final_metric not in SUPPORTED_METRICS:
                    raise BadRequestError(f"metric_type 必须是 {SUPPORTED_METRICS} 之一")
                if final_params is None:
                    final_params = default_dense_index_params(final_index_type)
            else:
                raise BadRequestError("本教学接口仅支持为 dense 或 sparse 向量字段创建索引")

            validate_milvus_name(final_name, "索引名称")
            index_params = build_single_index_params(
                field_name=field_name,
                index_type=final_index_type,
                metric_type=final_metric,
                index_name=final_name,
                params=final_params,
            )
            self._call("创建索引", self.client.create_index, collection_name, index_params)
            # 新建索引后重新 load，确保后续检索使用新索引
            try:
                self.client.load_collection(collection_name)
            except Exception as exc:  # pragma: no cover - 索引已建好，加载失败只记录
                logger.warning("创建索引后加载集合失败 name={} error={}", collection_name, exc)

        logger.info(
            "自定义索引创建成功 collection={} field={} index={} type={} metric={}",
            collection_name,
            field_name,
            final_name,
            final_index_type,
            final_metric,
        )
        return self._get_index_detail(collection_name, final_name)

    def drop_custom_index(self, collection_name: str, index_name: str) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            indexes = self._list_indexes_locked(collection_name)
            if not any(str(item.get("index_name")) == index_name for item in indexes):
                raise NotFoundError(f"索引 {index_name!r} 不存在于集合 {collection_name!r}", code="index_not_found")
            # 删除索引前需要先释放集合，否则服务端可能拒绝
            try:
                self.client.release_collection(collection_name)
            except Exception as exc:  # pragma: no cover
                logger.warning("删除索引前释放集合失败: {}", exc)
            self._call("删除索引", self.client.drop_index, collection_name, index_name)
            remaining = self._list_indexes_locked(collection_name)
            if remaining:
                try:
                    self.client.load_collection(collection_name)
                except Exception as exc:  # pragma: no cover
                    logger.warning("删除索引后重新加载集合失败: {}", exc)
        logger.info("索引已删除 collection={} index={}", collection_name, index_name)
        return {
            "collection_name": collection_name,
            "dropped_index": index_name,
            "remaining_indexes": remaining,
        }

    def _get_index_detail(self, collection_name: str, index_name: str) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            names = self._call("列出索引", self.client.list_indexes, collection_name)
            if index_name not in names:
                raise NotFoundError(f"索引 {index_name!r} 不存在", code="index_not_found")
            info = self._call("查看索引详情", self.client.describe_index, collection_name, index_name)
            normalized = dict(info)
            normalized["index_name"] = info.get("index_name", index_name)
            return normalized

    def describe_index(self, collection_name: str, index_name: str) -> dict[str, Any]:
        return self._get_index_detail(collection_name, index_name)

    # ------------------------------------------------------------------ #
    # 分区（Partition）：Milvus Lite 返回 501，Standalone 可用
    # ------------------------------------------------------------------ #
    def list_partitions(self, collection_name: str) -> list[str]:
        with self._lock:
            self._require_collection_locked(collection_name)
            return list(self._call("列出分区", self.client.list_partitions, collection_name))

    def create_partition(self, collection_name: str, partition_name: str) -> dict[str, Any]:
        partition_name = validate_milvus_name(partition_name, "分区名称")
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("创建分区", self.client.create_partition, collection_name, partition_name)
            partitions = list(self._call("列出分区", self.client.list_partitions, collection_name))
        logger.info("分区已创建 collection={} partition={}", collection_name, partition_name)
        return {"collection_name": collection_name, "partition_name": partition_name, "partitions": partitions}

    def drop_partition(self, collection_name: str, partition_name: str) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("删除分区", self.client.drop_partition, collection_name, partition_name)
            partitions = list(self._call("列出分区", self.client.list_partitions, collection_name))
        logger.info("分区已删除 collection={} partition={}", collection_name, partition_name)
        return {"collection_name": collection_name, "dropped_partition": partition_name, "partitions": partitions}

    def load_partitions(self, collection_name: str, partition_names: list[str]) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("加载分区", self.client.load_partitions, collection_name, partition_names)
        logger.info("分区已加载 collection={} partitions={}", collection_name, partition_names)
        return {"collection_name": collection_name, "action": "load", "partition_names": partition_names}

    def release_partitions(self, collection_name: str, partition_names: list[str]) -> dict[str, Any]:
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("释放分区", self.client.release_partitions, collection_name, partition_names)
        logger.info("分区已释放 collection={} partitions={}", collection_name, partition_names)
        return {"collection_name": collection_name, "action": "release", "partition_names": partition_names}

    # ------------------------------------------------------------------ #
    # 别名（Alias）：Milvus Lite 返回 501，Standalone 可用
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_aliases(result: Any) -> list[str]:
        """
        兼容不同版本 list_aliases 的返回形态：
        Milvus Lite / 部分版本返回 list[str]，pymilvus 2.5.18 + Standalone 返回
        {"aliases": [...], "collection_name": ..., "db_name": ...}。
        """
        if isinstance(result, dict):
            return [str(item) for item in (result.get("aliases") or [])]
        if isinstance(result, str):
            return [result]
        return [str(item) for item in (result or [])]

    def list_aliases(self, collection_name: str) -> list[str]:
        with self._lock:
            self._require_collection_locked(collection_name)
            result = self._call("列出别名", self.client.list_aliases, collection_name)
            return self._extract_aliases(result)

    def create_alias(self, collection_name: str, alias: str) -> dict[str, Any]:
        alias = validate_milvus_name(alias, "别名")
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("创建别名", self.client.create_alias, collection_name, alias)
            result = self._call("列出别名", self.client.list_aliases, collection_name)
            aliases = self._extract_aliases(result)
        logger.info("别名已创建 collection={} alias={}", collection_name, alias)
        return {"collection_name": collection_name, "alias": alias, "action": "create", "aliases": aliases}

    def alter_alias(self, collection_name: str, alias: str) -> dict[str, Any]:
        alias = validate_milvus_name(alias, "别名")
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("修改别名", self.client.alter_alias, collection_name, alias)
            result = self._call("列出别名", self.client.list_aliases, collection_name)
            aliases = self._extract_aliases(result)
        logger.info("别名已指向新集合 collection={} alias={}", collection_name, alias)
        return {"collection_name": collection_name, "alias": alias, "action": "alter", "aliases": aliases}

    def drop_alias(self, collection_name: str, alias: str) -> dict[str, Any]:
        alias = validate_milvus_name(alias, "别名")
        with self._lock:
            self._require_collection_locked(collection_name)
            self._call("删除别名", self.client.drop_alias, alias)
            result = self._call("列出别名", self.client.list_aliases, collection_name)
            aliases = self._extract_aliases(result)
        logger.info("别名已删除 collection={} alias={}", collection_name, alias)
        return {"collection_name": collection_name, "alias": alias, "action": "drop", "aliases": aliases}

    # ------------------------------------------------------------------ #
    # 写入 / 更新 / 删除（Insert / Upsert / Delete）
    # ------------------------------------------------------------------ #
    def insert_records(self, collection_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        """批量插入：自动生成 dense 向量，BM25 开启时由 Milvus Function 自动生成 sparse 向量。"""
        if not records:
            raise BadRequestError("records 不能为空")
        with self._lock:
            self._require_collection_locked(collection_name)

        # Embedding 可能是外部 HTTP 调用，放在锁外执行
        vectors = self.embedding.embed_documents([record["text"] for record in records])
        if len(vectors) != len(records):
            raise ExternalServiceError("Embedding 返回数量与输入记录数量不一致", code="embedding_error")

        inserted_ids: list[str] = []
        with self._lock:
            rows, ids = self._build_rows_locked(collection_name, records, vectors, require_id=False)
            for start in range(0, len(rows), INSERT_BATCH_SIZE):
                batch_rows = rows[start : start + INSERT_BATCH_SIZE]
                result = self._call("插入数据", self.client.insert, collection_name, batch_rows)
                batch_ids = result.get("ids") if isinstance(result, dict) else None
                inserted_ids.extend(str(item) for item in (batch_ids or [row[PK_FIELD] for row in batch_rows]))

        logger.info("插入成功 collection={} count={}", collection_name, len(inserted_ids))
        return {"collection_name": collection_name, "insert_count": len(inserted_ids), "ids": inserted_ids}

    def upsert_records(self, collection_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Upsert：按主键覆盖或新增（整行替换语义，未提供的字段会使用默认值/失效，调用方应传完整记录）。"""
        if not records:
            raise BadRequestError("records 不能为空")
        for record in records:
            if not record.get("id"):
                raise BadRequestError("upsert 的每条记录都必须显式提供主键 id")
        with self._lock:
            self._require_collection_locked(collection_name)

        vectors = self.embedding.embed_documents([record["text"] for record in records])
        if len(vectors) != len(records):
            raise ExternalServiceError("Embedding 返回数量与输入记录数量不一致", code="embedding_error")

        upserted_ids: list[str] = []
        with self._lock:
            rows, ids = self._build_rows_locked(collection_name, records, vectors, require_id=True)
            for start in range(0, len(rows), INSERT_BATCH_SIZE):
                batch_rows = rows[start : start + INSERT_BATCH_SIZE]
                result = self._call("Upsert 数据", self.client.upsert, collection_name, batch_rows)
                if isinstance(result, dict):
                    batch_ids = result.get("primary_keys") or result.get("ids") or []
                else:
                    batch_ids = []
                upserted_ids.extend(str(item) for item in (batch_ids or [row[PK_FIELD] for row in batch_rows]))

        logger.info("Upsert 成功 collection={} count={}", collection_name, len(upserted_ids))
        return {"collection_name": collection_name, "upsert_count": len(upserted_ids), "ids": upserted_ids}

    def delete_records(
        self,
        collection_name: str,
        *,
        ids: list[str] | None = None,
        filter: str | None = None,
    ) -> dict[str, Any]:
        """按主键或过滤条件删除；两者必须且只能提供一个。"""
        has_ids = bool(ids)
        has_filter = bool(filter and filter.strip())
        if has_ids == has_filter:
            raise BadRequestError("ids 与 filter 必须且只能提供一个（过滤表达式不能为空）")

        with self._lock:
            self._require_collection_locked(collection_name)
            if has_ids:
                result = self._call("按主键删除", self.client.delete, collection_name, ids=[str(item) for item in ids or []])
            else:
                result = self._call("按条件删除", self.client.delete, collection_name, filter=filter)

        if isinstance(result, dict):
            deleted_count = int(result.get("delete_count", 0))
        else:
            deleted_count = len(result or [])
        logger.info(
            "删除完成 collection={} by={} count={}",
            collection_name,
            "ids" if has_ids else "filter",
            deleted_count,
        )
        return {
            "collection_name": collection_name,
            "deleted_count": deleted_count,
            "ids": ids or [],
            "filter": filter,
        }

    # ------------------------------------------------------------------ #
    # 查询（Get / Query / Count / Iterator）
    # ------------------------------------------------------------------ #
    def get_record(self, collection_name: str, record_id: str) -> dict[str, Any]:
        """按主键查询单条记录（MilvusClient.get 的底层也是带 id in [...] 的 query）。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            fields = self._resolve_output_fields_locked(collection_name, None)
            rows = self._query_call(
                "按主键查询",
                self.client.get,
                collection_name=collection_name,
                ids=[str(record_id)],
                output_fields=fields,
            )
        if not rows:
            raise NotFoundError(f"记录 {record_id!r} 不存在于集合 {collection_name!r}", code="record_not_found")
        return to_plain(rows[0])

    def query_records(
        self,
        collection_name: str,
        *,
        filter: str = "",
        limit: int = 10,
        output_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        """标量条件查询：学习 ==、!=、>、in、like、ARRAY_CONTAINS、JSON 访问等过滤语法。"""
        if limit < 1:
            raise BadRequestError("limit 必须大于 0")
        with self._lock:
            self._require_collection_locked(collection_name)
            fields = self._resolve_output_fields_locked(collection_name, output_fields)
            # 注意：filter 为空时 Milvus 要求必须显式提供 limit，因此这里始终传入 limit
            rows = self._query_call(
                "条件查询",
                self.client.query,
                collection_name=collection_name,
                filter=filter or "",
                limit=limit,
                output_fields=fields,
            )
        plain_rows = [to_plain(row) for row in rows]
        return {
            "collection_name": collection_name,
            "filter": filter,
            "limit": limit,
            "count": len(plain_rows),
            "records": plain_rows,
        }

    def count_records(self, collection_name: str, *, filter: str = "") -> dict[str, Any]:
        """使用 count(*) 聚合统计满足条件的行数。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            rows = self._query_call(
                "统计记录数",
                self.client.query,
                collection_name=collection_name,
                filter=filter or "",
                output_fields=["count(*)"],
            )
        count = int(rows[0]["count(*)"]) if rows else 0
        return {"collection_name": collection_name, "filter": filter, "count": count}

    def list_all_records(
        self,
        collection_name: str,
        *,
        filter: str = "",
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        全量导出（教学：query_iterator 分批拉取，适合数据量超过单次 query 上限的场景）。
        Milvus Lite 某些版本对 iterator + 特定字段组合存在兼容问题，失败时降级为 query(limit=16384)。
        """
        with self._lock:
            self._require_collection_locked(collection_name)
            fields = self._resolve_output_fields_locked(collection_name, output_fields)

            def _via_iterator() -> list[dict[str, Any]]:
                iterator = self._call(
                    "创建查询迭代器",
                    self.client.query_iterator,
                    collection_name=collection_name,
                    batch_size=500,
                    filter=filter or "",
                    output_fields=fields,
                )
                rows: list[dict[str, Any]] = []
                try:
                    while True:
                        batch = self._query_call("迭代查询", iterator.next)
                        if not batch:
                            break
                        rows.extend(batch)
                finally:
                    try:
                        iterator.close()
                    except Exception:  # pragma: no cover
                        pass
                return rows

            try:
                return [to_plain(row) for row in _via_iterator()]
            except AppError as exc:
                logger.warning("query_iterator 不可用，降级为 query(limit=16384): {}", exc.message)
                rows = self._query_call(
                    "全量查询",
                    self.client.query,
                    collection_name=collection_name,
                    filter=filter or "",
                    limit=16384,
                    output_fields=fields,
                )
                return [to_plain(row) for row in rows]

    # ------------------------------------------------------------------ #
    # 检索（Search / Hybrid Search）
    # ------------------------------------------------------------------ #
    def vector_search(
        self,
        collection_name: str,
        query: str,
        *,
        top_k: int = 5,
        filter: str = "",
        output_fields: list[str] | None = None,
        offset: int = 0,
        ef: int | None = None,
        nprobe: int | None = None,
        radius: float | None = None,
        range_filter: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """稠密向量检索（ANN）：embedding(query) -> dense 索引 -> top_k 结果。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            fields = self._resolve_output_fields_locked(collection_name, output_fields)
            search_params, score_type = self._dense_search_params_locked(
                collection_name, ef=ef, nprobe=nprobe, radius=radius, range_filter=range_filter
            )

        # 查询向量化放在锁外，避免阻塞其他 Milvus 操作
        query_vector = self.embedding.embed_query(query)

        with self._lock:
            raw_hits = self._call(
                "向量检索",
                self.client.search,
                collection_name=collection_name,
                data=[query_vector],
                anns_field=DENSE_FIELD,
                limit=top_k,
                filter=filter or "",
                output_fields=fields,
                offset=offset,
                search_params=search_params,
            )
        hits = self._format_hits(raw_hits, score_type)
        meta = {"metric_type": search_params["metric_type"], "search_params": search_params, "offset": offset}
        return hits, meta

    def keyword_search(
        self,
        collection_name: str,
        query: str,
        *,
        top_k: int = 5,
        filter: str = "",
        output_fields: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """BM25 全文检索：直接把查询字符串传给 sparse 字段，由分析器分词并计算 BM25 分数。"""
        with self._lock:
            self._require_collection_locked(collection_name)
            desc, fields = self._describe_fields_locked(collection_name)
            if SPARSE_FIELD not in fields:
                raise BadRequestError("集合未启用 BM25（缺少 sparse 字段），创建集合时请设置 enable_bm25=true")
            # 确认 sparse 索引存在，缺失时给出清晰提示
            self._get_index_for_field_locked(collection_name, SPARSE_FIELD)
            output = self._resolve_output_fields_locked(collection_name, output_fields, fields=fields)
            raw_hits = self._call(
                "BM25 全文检索",
                self.client.search,
                collection_name=collection_name,
                data=[query],
                anns_field=SPARSE_FIELD,
                limit=top_k,
                filter=filter or "",
                output_fields=output,
                search_params={"metric_type": "BM25"},
            )
            analyzer_hint = fields.get(TEXT_FIELD, {}).get("params", {}).get("analyzer_params")
            if isinstance(analyzer_hint, str):
                try:
                    import json

                    analyzer_hint = json.loads(analyzer_hint).get("type", analyzer_hint)
                except Exception:  # pragma: no cover
                    pass
        hits = self._format_hits(raw_hits, "bm25")
        return hits, {"metric_type": "BM25", "anns_field": SPARSE_FIELD, "analyzer": analyzer_hint}

    def hybrid_search(
        self,
        collection_name: str,
        query: str,
        *,
        top_k: int = 5,
        filter: str = "",
        output_fields: list[str] | None = None,
        ranker: str = "rrf",
        dense_weight: float = 0.7,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        混合检索：dense（语义）+ sparse BM25（关键词）两路召回，再用 RRFRanker 或 WeightedRanker 融合。
        - RRF：只看排名不看原始分数，无需调权重，鲁棒性好；
        - Weighted：先归一化分数再加权求和，dense_weight 控制语义与关键词的偏向。
        """
        ranker_name = ranker.lower()
        if ranker_name not in {"rrf", "weighted"}:
            raise BadRequestError("ranker 只支持 rrf 或 weighted")
        if not 0 < dense_weight < 1:
            raise BadRequestError("dense_weight 必须在 (0, 1) 之间")
        if candidate_k < top_k:
            raise BadRequestError("candidate_k 必须大于或等于 top_k")

        with self._lock:
            self._require_collection_locked(collection_name)
            _, fields = self._describe_fields_locked(collection_name)
            if SPARSE_FIELD not in fields:
                raise BadRequestError("集合未启用 BM25（缺少 sparse 字段），无法执行混合检索")
            self._get_index_for_field_locked(collection_name, SPARSE_FIELD)
            dense_params, _ = self._dense_search_params_locked(collection_name)
            output = self._resolve_output_fields_locked(collection_name, output_fields, fields=fields)

        query_vector = self.embedding.embed_query(query)
        filter_expr = filter.strip() or None
        requests = [
            AnnSearchRequest(
                data=[query_vector],
                anns_field=DENSE_FIELD,
                param=dense_params,
                limit=candidate_k,
                expr=filter_expr,
            ),
            AnnSearchRequest(
                data=[query],
                anns_field=SPARSE_FIELD,
                param={"metric_type": "BM25"},
                limit=candidate_k,
                expr=filter_expr,
            ),
        ]

        if ranker_name == "rrf":
            ranker_obj: RRFRanker | WeightedRanker = RRFRanker(k=rrf_k)
            score_type = "rrf"
        else:
            sparse_weight = round(1.0 - dense_weight, 6)
            ranker_obj = WeightedRanker(float(dense_weight), float(sparse_weight))
            score_type = "weighted"

        with self._lock:
            raw_hits = self._call(
                "混合检索",
                self.client.hybrid_search,
                collection_name=collection_name,
                reqs=requests,
                ranker=ranker_obj,
                limit=top_k,
                output_fields=output,
            )
        hits = self._format_hits(raw_hits, score_type)
        meta: dict[str, Any] = {
            "ranker": ranker_name,
            "candidate_k": candidate_k,
            "anns_fields": [DENSE_FIELD, SPARSE_FIELD],
            "dense_search_params": dense_params,
        }
        if ranker_name == "rrf":
            meta["rrf_k"] = rrf_k
        else:
            meta["dense_weight"] = dense_weight
            meta["sparse_weight"] = round(1.0 - dense_weight, 6)
        return hits, meta
