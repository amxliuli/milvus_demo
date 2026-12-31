"""
文件说明：配置加载、MILVUS_URI 环境变量兼容与别名返回值兼容的单元测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app.core.config import Settings
from app.services.milvus_service import MilvusService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_settings_reads_local_milvus_uri_from_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("MILVUS_URI=./data/from_dotenv.db\nEMBEDDING_DIM=128\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.milvus_uri == "./data/from_dotenv.db"
    assert settings.is_milvus_lite is True
    assert settings.embedding_dim == 128


def test_exported_local_milvus_uri_does_not_break_pymilvus_import(tmp_path: Path) -> None:
    local_db = str(tmp_path / "exported.db")
    env = os.environ.copy()
    env["MILVUS_URI"] = local_db
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    code = (
        "import app;"
        "from app.core.config import Settings;"
        "import pymilvus;"
        "s = Settings(_env_file=None);"
        "print(s.milvus_uri);"
        "print(s.is_milvus_lite);"
        "print(bool(pymilvus.__version__))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines() == [local_db, "True", "True"]


def test_extract_aliases_supports_both_list_and_dict_shapes() -> None:
    # Milvus Lite 版本返回 list[str]；pymilvus 2.5.18 + Standalone 返回 dict
    assert MilvusService._extract_aliases(["alias_a", "alias_b"]) == ["alias_a", "alias_b"]
    assert (
        MilvusService._extract_aliases(
            {"aliases": ["alias_a"], "collection_name": "c", "db_name": "default"}
        )
        == ["alias_a"]
    )
    assert MilvusService._extract_aliases("alias_a") == ["alias_a"]
    assert MilvusService._extract_aliases(None) == []
