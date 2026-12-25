"""日志配置工具."""

import logging
import sys

_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


def setup_logging(level: int = logging.INFO) -> None:
    """配置全局日志格式与级别，应用启动时调用一次."""
    logging.basicConfig(
        level=level,
        format=_FMT,
        datefmt=_DATEFMT,
        stream=sys.stdout,
        force=True,
    )
