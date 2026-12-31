"""
文件说明：集合、索引、加载/释放、分区、别名相关路由。
时间：2026-12-31
作者：amx
版本：0.1.0

路由按学习顺序组织：集合 CRUD -> 索引管理 -> 分区（Standalone）-> 别名（Standalone）。
"""

from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import MilvusDep, SettingsDep, resolve_collection_name
from app.models.collection import (
    AliasRequest,
    CreateCollectionRequest,
    CreateIndexRequest,
    PartitionCreateRequest,
    PartitionNamesRequest,
)

router = APIRouter(prefix="/collections", tags=["集合、索引、分区与别名"])


# ---------------------------------------------------------------------- #
# Collection
# ---------------------------------------------------------------------- #
@router.get("", summary="列出所有集合")
def list_collections(milvus: MilvusDep) -> dict:
    collections = milvus.list_collections()
    return {"count": len(collections), "collections": collections}


@router.post("", status_code=status.HTTP_201_CREATED, summary="创建集合（标准 Demo Schema）")
def create_collection(payload: CreateCollectionRequest, settings: SettingsDep, milvus: MilvusDep) -> dict:
    """
    执行完整生命周期：创建 Collection Schema -> 创建稠密/稀疏索引 -> load 集合。
    如果集合已存在返回 409；如果索引类型不被当前部署支持（如 Lite 下选 HNSW）会回滚并返回 400。
    """
    name = resolve_collection_name(payload.name, settings)
    return milvus.create_collection(
        name,
        description=payload.description,
        metric_type=payload.metric_type,
        dense_index_type=payload.dense_index_type,
        consistency_level=payload.consistency_level,
        enable_bm25=payload.enable_bm25,
        bm25_analyzer=payload.bm25_analyzer,
    )


@router.get("/{collection_name}", summary="查看集合：字段、索引、统计、加载状态")
def describe_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.describe_collection(collection_name)


@router.delete("/{collection_name}", summary="删除集合（不可恢复）")
def drop_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.drop_collection(collection_name)


@router.post("/{collection_name}/load", summary="加载集合到查询内存（load）")
def load_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.load_collection(collection_name)


@router.post("/{collection_name}/release", summary="从查询内存释放集合（release）")
def release_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.release_collection(collection_name)


@router.post("/{collection_name}/flush", summary="手动 flush 增量数据")
def flush_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.flush_collection(collection_name)


@router.post("/{collection_name}/compact", summary="手动 compact 合并 segment（Lite 受限）")
def compact_collection(collection_name: str, milvus: MilvusDep) -> dict:
    return milvus.compact_collection(collection_name)


# ---------------------------------------------------------------------- #
# Index
# ---------------------------------------------------------------------- #
@router.get("/{collection_name}/indexes", summary="列出集合同索引详情")
def list_indexes(collection_name: str, milvus: MilvusDep) -> dict:
    indexes = milvus.list_indexes(collection_name)
    return {"collection_name": collection_name, "count": len(indexes), "indexes": indexes}


@router.post("/{collection_name}/indexes", status_code=status.HTTP_201_CREATED, summary="创建自定义索引（需先删旧索引）")
def create_index(collection_name: str, payload: CreateIndexRequest, milvus: MilvusDep) -> dict:
    """
    学习不同索引类型：dense 可试 AUTOINDEX / FLAT / IVF_FLAT（Lite）或 HNSW / IVF_SQ8（Standalone）；
    sparse 可试 SPARSE_INVERTED_INDEX。Milvus 一个字段只支持一个索引，替换前需先 DELETE 旧索引。
    """
    return milvus.create_custom_index(
        collection_name,
        field_name=payload.field_name,
        index_type=payload.index_type,
        metric_type=payload.metric_type,
        index_name=payload.index_name,
        params=payload.params,
    )


@router.get("/{collection_name}/indexes/{index_name}", summary="查看单个索引详情")
def describe_index(collection_name: str, index_name: str, milvus: MilvusDep) -> dict:
    return milvus.describe_index(collection_name, index_name)


@router.delete("/{collection_name}/indexes/{index_name}", summary="删除索引")
def drop_index(collection_name: str, index_name: str, milvus: MilvusDep) -> dict:
    return milvus.drop_custom_index(collection_name, index_name)


# ---------------------------------------------------------------------- #
# Partition（Milvus Lite 不支持，调用会返回 501 与提示）
# ---------------------------------------------------------------------- #
@router.get("/{collection_name}/partitions", summary="列出分区（Standalone）")
def list_partitions(collection_name: str, milvus: MilvusDep) -> dict:
    partitions = milvus.list_partitions(collection_name)
    return {"collection_name": collection_name, "count": len(partitions), "partitions": partitions}


@router.post("/{collection_name}/partitions", status_code=status.HTTP_201_CREATED, summary="创建分区（Standalone）")
def create_partition(collection_name: str, payload: PartitionCreateRequest, milvus: MilvusDep) -> dict:
    return milvus.create_partition(collection_name, payload.partition_name)


@router.delete("/{collection_name}/partitions/{partition_name}", summary="删除分区（Standalone）")
def drop_partition(collection_name: str, partition_name: str, milvus: MilvusDep) -> dict:
    return milvus.drop_partition(collection_name, partition_name)


@router.post("/{collection_name}/partitions/load", summary="加载分区（Standalone）")
def load_partitions(collection_name: str, payload: PartitionNamesRequest, milvus: MilvusDep) -> dict:
    return milvus.load_partitions(collection_name, payload.partition_names)


@router.post("/{collection_name}/partitions/release", summary="释放分区（Standalone）")
def release_partitions(collection_name: str, payload: PartitionNamesRequest, milvus: MilvusDep) -> dict:
    return milvus.release_partitions(collection_name, payload.partition_names)


# ---------------------------------------------------------------------- #
# Alias（Milvus Lite 不支持，调用会返回 501 与提示）
# ---------------------------------------------------------------------- #
@router.get("/{collection_name}/aliases", summary="列出别名（Standalone）")
def list_aliases(collection_name: str, milvus: MilvusDep) -> dict:
    aliases = milvus.list_aliases(collection_name)
    return {"collection_name": collection_name, "count": len(aliases), "aliases": aliases}


@router.post("/{collection_name}/aliases", status_code=status.HTTP_201_CREATED, summary="创建别名（Standalone）")
def create_alias(collection_name: str, payload: AliasRequest, milvus: MilvusDep) -> dict:
    return milvus.create_alias(collection_name, payload.alias)


@router.put("/{collection_name}/aliases/{alias}", summary="把别名原子指向当前集合（蓝绿切换）")
def alter_alias(collection_name: str, alias: str, milvus: MilvusDep) -> dict:
    return milvus.alter_alias(collection_name, alias)


@router.delete("/{collection_name}/aliases/{alias}", summary="删除别名（Standalone）")
def drop_alias(collection_name: str, alias: str, milvus: MilvusDep) -> dict:
    return milvus.drop_alias(collection_name, alias)
