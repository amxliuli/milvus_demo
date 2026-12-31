"""
文件说明：pytest 公共 fixture：每个测试函数独占一个 Milvus Lite 数据库与 TestClient。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.helpers import make_settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path / "test_milvus.db")


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    # 使用 with 触发 lifespan：启动时初始化 MilvusClient 并自动创建默认集合
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
