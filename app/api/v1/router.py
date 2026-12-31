"""
文件说明：汇总 v1 版本所有子路由。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import collections, learning, rag, records, search, system

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(collections.router)
api_router.include_router(records.router)
api_router.include_router(search.router)
api_router.include_router(rag.router)
api_router.include_router(learning.router)
