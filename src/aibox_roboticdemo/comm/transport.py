"""通信传输层抽象.

- Transport：面向字节的请求-响应通道（串口 / Mock）
- SerialTransport：pyserial 实现（真机：AIBOX 串口 <-> 机械臂）
- MockTransport：进程内模拟通道（对接 MockArmDevice，无硬件开发/测试）
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from aibox_roboticdemo.config.settings import SerialConfig
from aibox_roboticdemo.core.exceptions import CommunicationError

logger = logging.getLogger(__name__)


class Transport(ABC):
    """请求-响应传输通道接口."""

    @abstractmethod
    def open(self) -> None:
        """打开通道."""

    @abstractmethod
    def close(self) -> None:
        """关闭通道."""

    @abstractmethod
    def request(self, payload: str, timeout: float | None = None) -> str:
        """发送一行请求并阻塞等待一行响应."""


class SerialTransport(Transport):
    """pyserial 串口实现（真机路径）."""

    def __init__(self, config: SerialConfig) -> None:
        self.config = config
        self._serial = None

    def open(self) -> None:
        try:
            import serial
        except ImportError as exc:  # pragma: no cover
            raise CommunicationError("pyserial 未安装: uv add pyserial") from exc
        try:
            self._serial = serial.Serial(
                port=self.config.port,
                baudrate=self.config.baudrate,
                timeout=self.config.timeout,
            )
        except Exception as exc:
            raise CommunicationError(f"串口打开失败 {self.config.port}: {exc}") from exc
        logger.info("串口已打开: %s@%s", self.config.port, self.config.baudrate)

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None
            logger.info("串口已关闭")

    def request(self, payload: str, timeout: float | None = None) -> str:
        if self._serial is None:
            raise CommunicationError("串口未打开")
        if timeout is not None:
            self._serial.timeout = timeout
        self._serial.write((payload.rstrip("\n") + "\n").encode("utf-8"))
        line = self._serial.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise CommunicationError(f"串口响应超时 ({self.config.timeout}s)")
        return line


class MockTransport(Transport):
    """进程内模拟传输：直接对接 MockArmDevice（comm/mock_arm.py）."""

    def __init__(self, device) -> None:
        # device: aibox_roboticdemo.comm.mock_arm.MockArmDevice
        self.device = device
        self._opened = False

    def open(self) -> None:
        self._opened = True
        logger.info("模拟串口已打开（MockArmDevice 就绪）")

    def close(self) -> None:
        self._opened = False

    def request(self, payload: str, timeout: float | None = None) -> str:
        if not self._opened:
            raise CommunicationError("模拟串口未打开")
        return self.device.handle_line(payload)
