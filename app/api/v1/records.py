"""
文件说明：记录（切片）的插入、Upsert、按主键查询/删除、条件查询、计数与批量删除路由。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import MilvusDep
from app.models.record import (
    BatchInsertRequest,
    CountRequest,
    DeleteRequest,
    QueryRequest,
    RecordInsertRequest,
    RecordUpsertRequest,
)

router = APIRouter(prefix="/collections/{collection_name}/records", tags=["记录写入与标量查询"])


@router.post("", status_code=status.HTTP_201_CREATED, summary="insert 单条记录")
def insert_record(collection_name: str, payload: RecordInsertRequest, milvus: MilvusDep) -> dict:
    """服务端自动完成 text -> dense 向量化；BM25 开启时 sparse 由 Milvus 自动生成。"""
    result = milvus.insert_records(collection_name, [payload.model_dump()])
    return {
        "collection_name": collection_name,
        "insert_count": result["insert_count"],
        "ids": result["ids"],
    }


@router.post("/batch", status_code=status.HTTP_201_CREATED, summary="insert 批量记录")
def batch_insert_records(collection_name: str, payload: BatchInsertRequest, milvus: MilvusDep) -> dict:
    """一次请求写入多条记录；服务内部再按 64 条分片调用 insert，避免单次请求过大。"""
    result = milvus.insert_records(collection_name, [record.model_dump() for record in payload.records])
    return {
        "collection_name": collection_name,
        "insert_count": result["insert_count"],
        "ids": result["ids"],
    }


@router.put("", summary="upsert 单条记录（按主键覆盖或新增）")
def upsert_record(collection_name: str, payload: RecordUpsertRequest, milvus: MilvusDep) -> dict:
    """Upsert 是整行覆盖语义：存在同主键则更新，否则插入；未提供的字段会写成默认值，请传完整记录。"""
    result = milvus.upsert_records(collection_name, [payload.model_dump()])
    return {
        "collection_name": collection_name,
        "upsert_count": result["upsert_count"],
        "ids": result["ids"],
    }


@router.get("/{record_id}", summary="按主键 get 单条记录")
def get_record(collection_name: str, record_id: str, milvus: MilvusDep) -> dict:
    return milvus.get_record(collection_name, record_id)


@router.delete("/{record_id}", summary="按主键删除单条记录")
def delete_record(collection_name: str, record_id: str, milvus: MilvusDep) -> dict:
    # 先查一次，记录不存在时返回 404，语义比“删除 0 条”更清晰
    milvus.get_record(collection_name, record_id)
    return milvus.delete_records(collection_name, ids=[record_id])


@router.post("/query", summary="按过滤表达式查询（query）")
def query_records(collection_name: str, payload: QueryRequest, milvus: MilvusDep) -> dict:
    """过滤示例见 GET /api/v1/learning/filters；过滤值中的字符串请用双引号包裹。"""
    return milvus.query_records(
        collection_name,
        filter=payload.filter,
        limit=payload.limit,
        output_fields=payload.output_fields,
    )


@router.post("/count", summary="按过滤表达式计数（count(*)）")
def count_records(collection_name: str, payload: CountRequest, milvus: MilvusDep) -> dict:
    return milvus.count_records(collection_name, filter=payload.filter)


@router.post("/delete", summary="按 ids 或 filter 批量删除")
def delete_records(collection_name: str, payload: DeleteRequest, milvus: MilvusDep) -> dict:
    """ids 与 filter 必须且只能提供一个；filter 示例：source == "old.md" 或 category == "draft"。"""
    return milvus.delete_records(collection_name, ids=payload.ids, filter=payload.filter)
