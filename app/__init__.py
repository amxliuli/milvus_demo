"""
文件说明：Milvus 学习与 RAG 入门 Demo 应用包。
时间：2026-12-31
作者：amx
版本：0.1.0

环境变量兼容处理（重要）：
pymilvus 2.5 在 import 时会把环境变量 MILVUS_URI 当作 ORM 默认连接地址解析，且只接受网络地址。
本 Demo 的 MILVUS_URI 支持本地文件路径（Milvus Lite，如 ./data/milvus_demo.db）。
如果用户在 shell 中 export 了本地路径形式的 MILVUS_URI，import pymilvus 会直接抛出 ConnectionConfigException。
因此在导入任何 app 子模块前（本文件先于子模块执行），先把本地路径转存到 MILVUS_LOCAL_URI；
Settings.milvus_uri 通过 AliasChoices 同时兼容 MILVUS_URI 与 MILVUS_LOCAL_URI。
"""

from __future__ import annotations

import os

_NETWORK_PREFIXES = ("http://", "https://", "tcp://", "grpc://", "unix:")

_env_milvus_uri = os.environ.get("MILVUS_URI")
if _env_milvus_uri and not _env_milvus_uri.strip().lower().startswith(_NETWORK_PREFIXES):
    os.environ["MILVUS_LOCAL_URI"] = os.environ.pop("MILVUS_URI")
