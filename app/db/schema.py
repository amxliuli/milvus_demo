"""
文件说明：Milvus Collection Schema 与索引参数的统一构建逻辑。
时间：2026-12-31
作者：amx
版本：0.1.0

学习要点（本 Demo 的主集合结构）：
1. 主键 id 使用 VARCHAR 业务主键（doc_id:chunk_index），便于 upsert 幂等更新；
   如需数据库自动生成主键，创建 Schema 时把 FieldSchema 设为 auto_id=True 即可（见 scripts/orm_basics.py）。
2. 同时包含标量字段（VARCHAR / INT64 / ARRAY / JSON）与向量字段（FLOAT_VECTOR + SPARSE_FLOAT_VECTOR）。
3. Milvus 2.5+ 支持 BM25 Function：插入原文到 text 字段后，自动分词并生成 sparse 稀疏向量，
   无需业务代码手写稀疏向量；对 text 建 SPARSE_INVERTED_INDEX（metric_type=BM25）即可做全文检索。
4. enable_dynamic_field=True 允许插入 Schema 未定义的字段（通过 $meta 保存），适合字段频繁变化的场景。
5. 索引参数说明：
   - AUTOINDEX：Milvus 自动选择索引（Milvus Lite 下内部表现为 HNSW），最省心；
   - FLAT：暴力检索，100% 召回，适合小数据量或作为基线；
   - IVF_FLAT：倒排聚类索引，搜索参数 nprobe 越大越准但越慢；
   - HNSW：图索引，搜索参数 ef 越大越准但越慢（Milvus Lite 不支持直接创建 HNSW）；
   - 度量类型：COSINE（余弦相似度，越大越相似）、IP（内积，越大越相似）、L2（欧氏距离，越小越相似）。
"""

from __future__ import annotations

from typing import Any

from pymilvus import CollectionSchema, DataType, FieldSchema, Function, FunctionType
from pymilvus.milvus_client.index import IndexParams

# ===== 固定字段名 / 索引名，避免魔法字符串散落各处 =====
PK_FIELD = "id"
DOC_ID_FIELD = "doc_id"
CHUNK_INDEX_FIELD = "chunk_index"
TEXT_FIELD = "text"
SOURCE_FIELD = "source"
CATEGORY_FIELD = "category"
TAGS_FIELD = "tags"
META_FIELD = "meta"
CREATED_AT_FIELD = "created_at"
DENSE_FIELD = "dense"
SPARSE_FIELD = "sparse"

DENSE_INDEX_NAME = "dense_idx"
SPARSE_INDEX_NAME = "sparse_bm25_idx"
BM25_FUNCTION_NAME = "text_bm25"

# 业务字段（写入时由业务赋值）
RESERVED_FIELDS: frozenset[str] = frozenset(
    {
        PK_FIELD,
        DOC_ID_FIELD,
        CHUNK_INDEX_FIELD,
        TEXT_FIELD,
        SOURCE_FIELD,
        CATEGORY_FIELD,
        TAGS_FIELD,
        META_FIELD,
        CREATED_AT_FIELD,
        DENSE_FIELD,
        SPARSE_FIELD,
    }
)

# 默认查询/返回的标量字段（不包含 dense / sparse，避免响应体过大）
DEFAULT_SCALAR_FIELDS: list[str] = [
    PK_FIELD,
    DOC_ID_FIELD,
    CHUNK_INDEX_FIELD,
    TEXT_FIELD,
    SOURCE_FIELD,
    CATEGORY_FIELD,
    TAGS_FIELD,
    META_FIELD,
    CREATED_AT_FIELD,
]

# 允许的标量输出字段；动态字段由用户显式指定
SCALAR_OUTPUT_FIELDS: frozenset[str] = frozenset(DEFAULT_SCALAR_FIELDS)

VECTOR_FIELDS: frozenset[str] = frozenset({DENSE_FIELD, SPARSE_FIELD})

SUPPORTED_METRICS: tuple[str, ...] = ("COSINE", "IP", "L2")
SUPPORTED_CONSISTENCY_LEVELS: tuple[str, ...] = ("Strong", "Session", "Bounded", "Eventually")

# Milvus Lite 仅支持这几种稠密索引；Standalone / 集群支持得更多
LITE_DENSE_INDEX_TYPES: tuple[str, ...] = ("AUTOINDEX", "FLAT", "IVF_FLAT")
STANDALONE_DENSE_INDEX_TYPES: tuple[str, ...] = (
    "AUTOINDEX",
    "FLAT",
    "IVF_FLAT",
    "IVF_SQ8",
    "IVF_PQ",
    "HNSW",
    "SCANN",
    "DISKANN",
)


def escape_filter_string(value: str) -> str:
    """转义并引用过滤表达式中的字符串值，避免拼接过滤条件时被注入或语法报错。"""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_collection_schema(
    *,
    embedding_dim: int,
    enable_bm25: bool = True,
    bm25_analyzer: str = "chinese",
    description: str = "Milvus 学习 Demo 的知识切片集合",
) -> CollectionSchema:
    """构建包含稠密向量、可选 BM25 稀疏向量、标量字段与动态字段的 Schema。"""
    # 仅在开启 BM25 时传入 analyzer 相关参数，避免禁用时传入 None 触发参数校验错误
    text_analyzer_kwargs: dict[str, Any] = (
        {"enable_analyzer": True, "analyzer_params": {"type": bm25_analyzer}} if enable_bm25 else {}
    )
    fields = [
        FieldSchema(
            name=PK_FIELD,
            dtype=DataType.VARCHAR,
            max_length=128,
            is_primary=True,
            auto_id=False,
            description="业务主键，格式 doc_id:chunk_index",
        ),
        FieldSchema(name=DOC_ID_FIELD, dtype=DataType.VARCHAR, max_length=128, description="逻辑文档 ID"),
        FieldSchema(name=CHUNK_INDEX_FIELD, dtype=DataType.INT64, description="切片在文档内的序号，从 0 开始"),
        FieldSchema(
            name=TEXT_FIELD,
            dtype=DataType.VARCHAR,
            max_length=65535,
            description="切片原文；开启 BM25 时同时作为分词输入",
            **text_analyzer_kwargs,
        ),
        FieldSchema(name=SOURCE_FIELD, dtype=DataType.VARCHAR, max_length=512, description="来源文件名或 URL"),
        FieldSchema(name=CATEGORY_FIELD, dtype=DataType.VARCHAR, max_length=64, description="分类，用于标量过滤"),
        FieldSchema(
            name=TAGS_FIELD,
            dtype=DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=16,
            max_length=64,
            description="标签数组，可用 ARRAY_CONTAINS(tags, \"xxx\") 过滤",
        ),
        FieldSchema(name=META_FIELD, dtype=DataType.JSON, description="扩展元数据，可用 meta[\"key\"] 过滤"),
        FieldSchema(name=CREATED_AT_FIELD, dtype=DataType.INT64, description="写入时间戳（Unix 秒）"),
        FieldSchema(name=DENSE_FIELD, dtype=DataType.FLOAT_VECTOR, dim=embedding_dim, description="语义向量"),
    ]
    functions: list[Function] = []

    if enable_bm25:
        # 稀疏向量字段必须配合 BM25 Function 使用：插入时由 Milvus 根据 text 自动生成 sparse
        fields.append(FieldSchema(name=SPARSE_FIELD, dtype=DataType.SPARSE_FLOAT_VECTOR, description="BM25 稀疏向量（自动生成）"))
        functions.append(
            Function(
                name=BM25_FUNCTION_NAME,
                function_type=FunctionType.BM25,
                input_field_names=[TEXT_FIELD],
                output_field_names=[SPARSE_FIELD],
            )
        )

    return CollectionSchema(
        fields=fields,
        functions=functions,
        description=description,
        enable_dynamic_field=True,
    )


def default_dense_index_params(index_type: str) -> dict[str, Any]:
    """不同类型索引的建索引参数默认值。"""
    normalized = index_type.upper()
    if normalized == "HNSW":
        return {"M": 16, "efConstruction": 200}
    if normalized in {"IVF_FLAT", "IVF_SQ8", "IVF_PQ", "SCANN"}:
        return {"nlist": 128}
    return {}


def build_index_params(
    *,
    dense_index_type: str = "AUTOINDEX",
    metric_type: str = "COSINE",
    enable_bm25: bool = True,
) -> IndexParams:
    """构建稠密索引 + 稀疏索引参数，供 create_collection / create_index 使用。"""
    index_params = IndexParams()
    index_params.add_index(
        field_name=DENSE_FIELD,
        index_name=DENSE_INDEX_NAME,
        index_type=dense_index_type.upper(),
        metric_type=metric_type.upper(),
        params=default_dense_index_params(dense_index_type),
    )
    if enable_bm25:
        index_params.add_index(
            field_name=SPARSE_FIELD,
            index_name=SPARSE_INDEX_NAME,
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={},
        )
    return index_params


def build_single_index_params(
    *,
    field_name: str,
    index_type: str,
    metric_type: str,
    index_name: str,
    params: dict[str, Any] | None = None,
) -> IndexParams:
    """构建单个索引参数，用于运行期动态创建索引的教学接口。"""
    index_params = IndexParams()
    index_params.add_index(
        field_name=field_name,
        index_name=index_name,
        index_type=index_type.upper(),
        metric_type=metric_type.upper(),
        params=params if params is not None else default_dense_index_params(index_type),
    )
    return index_params
