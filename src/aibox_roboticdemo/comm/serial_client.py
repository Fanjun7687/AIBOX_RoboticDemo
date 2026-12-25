"""串口通信客户端（stub），后续可对接 pyserial."""

import logging

from aibox_roboticdemo.config.settings import SerialConfig
from aibox_roboticdemo.core.exceptions import CommunicationError

logger = logging.getLogger(__name__)


class SerialClient:
    """串口客户端：open / send / recv / close."""

    def __init__(self, config: SerialConfig) -> None:
        self.config = config
        self._opened = False

    def open(self) -> None:
        """打开串口."""
        logger.info(
            "打开串口: port=%s baudrate=%s", self.config.port, self.config.baudrate
        )
        raise CommunicationError(
            "串口功能尚未实现：请 uv add pyserial 后在 SerialClient 中对接"
        )

    def close(self) -> None:
        """关闭串口."""
        self._opened = False
