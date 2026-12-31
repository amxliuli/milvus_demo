"""
文件说明：启动 FastAPI 服务脚本：读取 .env 中的 HOST / PORT，支持 --reload 开发热重载。
时间：2026-12-31
作者：amx
版本：0.1.0

用法：
    uv run python -m scripts.run_server            # 使用 .env / 环境变量中的 HOST、PORT
    uv run python -m scripts.run_server --reload   # 开发模式：代码变更自动重启
说明：直接使用 `uv run uvicorn app.main:app --reload` 也可以，只是 HOST / PORT 以命令行参数为准。
"""

from __future__ import annotations

import sys

import uvicorn

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    reload_enabled = "--reload" in sys.argv[1:]
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=reload_enabled,
        log_config=None,  # 日志由 app.core.logging 接管，避免 uvicorn 再配置一套格式
    )


if __name__ == "__main__":
    main()
