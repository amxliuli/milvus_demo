"""
文件说明：记录写入、Upsert、查询、删除的请求模型。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.db.schema import RESERVED_FIELDS, VECTOR_FIELDS


class RecordBase(BaseModel):
    """单条知识切片的基础字段；text 会自动向量化为 dense，BM25 开启时自动生成 sparse。"""

    text: str = Field(min_length=1, max_length=4000, description="切片原文", examples=["Milvus 是一个云原生向量数据库。"])
    doc_id: str | None = Field(default=None, max_length=128, description="逻辑文档 ID；不填会自动生成 manual-xxxx")
    chunk_index: int = Field(default=0, ge=0, le=1_000_000, description="切片序号")
    source: str = Field(default="manual", max_length=512, description="来源文件名或 URL")
    category: str = Field(default="general", max_length=64, description="分类，用于标量过滤")
    tags: list[str] = Field(default_factory=list, max_length=16, description="标签数组，最多 16 个")
    meta: dict[str, Any] = Field(default_factory=dict, description="JSON 扩展元数据，可用 meta[\"key\"] 过滤")
    extra: dict[str, Any] | None = Field(
        default=None,
        description="动态字段（Schema 未定义的字段），要求集合 enable_dynamic_field=true；不能与保留字段重名",
        examples=[{"tenant": "team_a", "priority": 1}],
    )

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, tags: list[str]) -> list[str]:
        for tag in tags:
            if not tag or len(tag) > 64:
                raise ValueError("每个 tag 长度必须在 1~64 之间")
        return tags

    @model_validator(mode="after")
    def validate_extra(self) -> RecordBase:
        if self.extra:
            for key in self.extra:
                if not key or key in RESERVED_FIELDS or str(key).startswith("$"):
                    raise ValueError(f"extra 中的字段名 {key!r} 是保留字段，不能作为动态字段")
        return self


class RecordInsertRequest(RecordBase):
    """插入单条记录；id 为空时按 doc_id:chunk_index 生成业务主键。"""

    id: str | None = Field(default=None, min_length=1, max_length=128, description="业务主键；不填按 doc_id:chunk_index 生成")


class RecordUpsertRequest(RecordBase):
    """Upsert 单条记录：必须显式指定主键，存在则整行覆盖，不存在则插入。"""

    id: str = Field(min_length=1, max_length=128, description="业务主键（必填）", examples=["milvus-intro:0"])


class BatchInsertRequest(BaseModel):
    records: list[RecordInsertRequest] = Field(min_length=1, max_length=128, description="待插入记录列表，最多 128 条")


class QueryRequest(BaseModel):
    filter: str = Field(default="", description='过滤表达式，留空表示查询全部；示例：category == "milvus" and chunk_index == 0')
    limit: int = Field(default=10, ge=1, le=1000, description="最多返回条数（Milvus 要求空表达式查询必须带 limit）")
    output_fields: list[str] | None = Field(
        default=None,
        description="返回的标量字段；不填返回全部标量字段。不支持 dense/sparse，动态字段可直接写字段名",
    )

    @field_validator("output_fields")
    @classmethod
    def validate_output_fields(cls, value: list[str] | None) -> list[str] | None:
        if value and any(field in VECTOR_FIELDS for field in value):
            raise ValueError("output_fields 不支持 dense / sparse 向量字段")
        return value


class CountRequest(BaseModel):
    filter: str = Field(default="", description="统计条件，留空统计集合全部行数")


class DeleteRequest(BaseModel):
    ids: list[str] | None = Field(default=None, description="按主键批量删除")
    filter: str | None = Field(default=None, description="按过滤表达式删除，例如 source == \"old.md\"")

    @model_validator(mode="after")
    def validate_target(self) -> DeleteRequest:
        has_ids = bool(self.ids)
        has_filter = bool(self.filter and self.filter.strip())
        if has_ids == has_filter:
            raise ValueError("ids 与 filter 必须且只能提供一个（filter 不能是空白字符串）")
        return self
