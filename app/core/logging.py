"""
文件说明：loguru 日志初始化，并把标准库 logging（uvicorn / pymilvus 等）桥接到 loguru。
时间：2026-12-31
作者：amx
版本：0.1.0

学习要点：
1. 控制台 + 文件双输出，文件按大小轮转并按天保留。
2. 通过 logger.contextualize(request_id=...) 让同一请求链路的日志带上相同 request_id。
3. 使用 InterceptHandler 接管 uvicorn、pymilvus 的标准库日志，统一格式与落盘。
"""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path

from loguru import logger

from app.core.config import Settings

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[request_id]}</cyan> | "
    "<level>{name}</level>:<level>{function}</level>:<level>{line}</level> - "
    "<level>{message}</level>"
)


class InterceptHandler(logging.Handler):
    """把 logging.LogRecord 转发给 loguru，保留调用栈深度与异常信息。"""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = inspect.currentframe(), 0
        while frame and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def setup_logging(settings: Settings) -> None:
    """初始化日志。重复调用是安全的：会先移除所有已有 sink 再重新挂载。"""
    logger.remove()
    logger.configure(extra={"request_id": "-"})

    # 控制台：便于开发时实时观察
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format=LOG_FORMAT,
        colorize=True,
        backtrace=False,
        diagnose=False,
    )

    # 文件：便于回看请求链路；enqueue=True 避免多线程写文件阻塞业务线程
    if settings.log_to_file:
        log_path = Path(settings.log_dir) / "app.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            level=settings.log_level,
            format=LOG_FORMAT,
            rotation=settings.log_rotation,
            retention=settings.log_retention,
            encoding="utf-8",
            enqueue=True,
            backtrace=False,
            diagnose=False,
        )

    # 接管标准库 logging，避免 uvicorn / pymilvus 的日志另起一套格式
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "pymilvus"):
        std_logger = logging.getLogger(logger_name)
        std_logger.handlers = [InterceptHandler()]
        std_logger.propagate = False

    # 降低第三方库噪音：
    # - pymilvus 会把可预期的 RPC 错误先打一条 ERROR，业务层已翻译为更友好的 AppError，这里不再重复输出；
    # - uvicorn.access 与 Demo 的 RequestContextMiddleware 访问日志重复，关闭其输出；
    # - httpx 每次外部请求都会打 INFO，保留 WARNING 即可。
    logging.getLogger("pymilvus").setLevel(logging.CRITICAL)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
