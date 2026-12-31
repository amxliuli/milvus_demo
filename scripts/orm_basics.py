"""
文件说明：独立脚本：使用 pymilvus ORM 风格 API（connections / Collection / FieldSchema）完成一次完整操作。
时间：2026-12-31
作者：amx
版本：0.1.0

为什么单独写这个脚本：
- 本 Demo 的 HTTP 服务使用高层 MilvusClient；ORM 风格 API 在资料与老项目中仍很常见（Collection、utility、Hit）。
- 本脚本使用独立的 MILVUS_URI（默认 ./data/orm_demo.db），不会影响主 Demo 的集合。
- 演示知识点：auto_id 自增主键、FLAT 索引、load、insert（列式数据）、search、query、delete、drop。

用法：
    uv run python -m scripts.orm_basics
    ORM_DEMO_URI=http://localhost:19530 uv run python -m scripts.orm_basics   # 指定其他 Milvus 地址
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from loguru import logger

COLLECTION_NAME = "orm_basics_demo"
ALIAS = "orm_demo"
NETWORK_PREFIXES = ("http://", "https://", "tcp://", "grpc://", "unix:")


def _resolve_uri_and_clean_env() -> str:
    """
    选择 ORM 演示使用的 Milvus 地址，并规避 pymilvus 的环境变量坑：
    pymilvus 2.5 在 import 时会把环境变量 MILVUS_URI 当作 ORM 远程地址解析，本地文件路径会导致 import 失败。
    这里在 import pymilvus 之前把本地路径形式的 MILVUS_URI 取出并从环境变量移除。
    优先级：ORM_DEMO_URI > 本地路径形式的 MILVUS_URI > ./data/orm_demo.db
    """
    uri = os.getenv("ORM_DEMO_URI")
    env_milvus_uri = os.getenv("MILVUS_URI")
    if env_milvus_uri and not env_milvus_uri.strip().lower().startswith(NETWORK_PREFIXES):
        os.environ.pop("MILVUS_URI", None)
        uri = uri or env_milvus_uri
    return uri or "./data/orm_demo.db"


def main() -> None:
    uri = _resolve_uri_and_clean_env()

    # 延迟导入：必须先完成环境变量清理，再 import pymilvus
    from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

    # milvus-lite 2.5.1 内部使用 pkg_resources，屏蔽弃用警告
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

    if not uri.strip().lower().startswith(NETWORK_PREFIXES):
        Path(uri).expanduser().parent.mkdir(parents=True, exist_ok=True)

    connections.connect(alias=ALIAS, uri=uri)
    logger.info("ORM 已连接 alias={} uri={}", ALIAS, uri)

    try:
        # 1. 可重复执行：先清理同名集合
        if utility.has_collection(COLLECTION_NAME, using=ALIAS):
            utility.drop_collection(COLLECTION_NAME, using=ALIAS)
            logger.info("已删除旧的演示集合 {}", COLLECTION_NAME)

        # 2. 定义 Schema：与 MilvusClient 的 FieldSchema 相同，只是最后交给 Collection 管理
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=4),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=32),
        ]
        schema = CollectionSchema(fields=fields, description="ORM 基础演示：auto_id + FLAT + L2")
        collection = Collection(name=COLLECTION_NAME, schema=schema, using=ALIAS)
        logger.info("集合已创建（注意：主键 id 由 Milvus 自动生成）")

        # 3. 建索引：Milvus Lite 只支持 FLAT / IVF_FLAT / AUTOINDEX，这里用 FLAT 暴力检索
        collection.create_index(
            field_name="vector",
            index_params={"index_type": "FLAT", "metric_type": "L2", "params": {}},
        )
        collection.load()
        logger.info("FLAT 索引创建并 load 完成")

        # 4. 插入：ORM 使用“列式”数据，auto_id 的 id 列不需要传
        texts = ["Milvus ORM 示例：向量检索", "Milvus ORM 示例：标量过滤", "FastAPI 示例：Web API"]
        vectors = [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1], [0.0, 1.0, 0.0, 0.0]]
        categories = ["milvus", "milvus", "fastapi"]
        insert_result = collection.insert([texts, vectors, categories])
        logger.info("插入成功 auto_id primary_keys={}", insert_result.primary_keys)
        collection.flush()

        # 5. 检索：L2 距离越小越相似；Hit 的 entity.get 读取 output_fields
        results = collection.search(
            data=[[0.1, 0.2, 0.3, 0.4]],
            anns_field="vector",
            param={"metric_type": "L2", "params": {}},
            limit=2,
            output_fields=["text", "category"],
        )
        logger.info("向量检索结果（L2 距离越小越相似）：")
        for hit in results[0]:
            logger.info("  id={} distance={:.4f} text={} category={}", hit.id, hit.distance, hit.entity.get("text"), hit.entity.get("category"))

        # 6. 标量查询：expr 即过滤表达式
        rows = collection.query(expr='category == "milvus"', output_fields=["id", "text", "category"], limit=10)
        logger.info("query(category == milvus) 得到 {} 行：{}", len(rows), rows)

        # 7. 删除与清理
        delete_result = collection.delete(expr='category == "fastapi"')
        logger.info("delete(category == fastapi) 结果：{}", delete_result)
        collection.release()
    finally:
        if utility.has_collection(COLLECTION_NAME, using=ALIAS):
            utility.drop_collection(COLLECTION_NAME, using=ALIAS)
        connections.disconnect(ALIAS)
        logger.info("演示集合已清理，ORM 连接已断开")


if __name__ == "__main__":
    main()
