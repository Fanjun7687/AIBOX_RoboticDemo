"""机械臂协议适配器.

设计要点（评估文档 v1.2）：
- 机械臂型号未定，comm 层按协议适配器模式设计，屏蔽差异
- 硬性前提：位置式指令（关节角/位姿目标）——开环手眼标定的成立前提
- MockJsonProtocol：行式 JSON 协议，配合 MockArmDevice 完成全链路模拟
- GenericSerialProtocol：真机厂商协议占位（型号定型后实现帧格式）
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

from aibox_roboticdemo.core.exceptions import CommunicationError
from aibox_roboticdemo.comm.transport import Transport

logger = logging.getLogger(__name__)


class ArmProtocol(ABC):
    """机械臂协议接口（位置式指令 + 夹爪角回读）."""

    @abstractmethod
    def handshake(self) -> dict:
        """握手，获取机械臂状态."""

    @abstractmethod
    def move_joints(self, joints: list[float], speed: float) -> dict:
        """位置式运动指令（关节角目标或笛卡尔目标，取决于机型）."""

    @abstractmethod
    def gripper_set(self, angle: float) -> dict:
        """夹爪开合指令（角度目标）."""

    @abstractmethod
    def read_gripper_angle(self) -> float:
        """回读夹爪当前角度（已确认能力）."""

    @abstractmethod
    def estop(self) -> None:
        """急停."""


class MockJsonProtocol(ArmProtocol):
    """行式 JSON 协议（模拟）：{"cmd": "...", ...}\n -> {"ok": true, ...}"""

    def __init__(self, transport: Transport, timeout: float = 1.0) -> None:
        self.transport = transport
        self.timeout = timeout

    def _request(self, payload: dict) -> dict:
        line = json.dumps(payload, ensure_ascii=False)
        resp = self.transport.request(line, timeout=self.timeout)
        try:
            data = json.loads(resp)
        except json.JSONDecodeError as exc:
            raise CommunicationError(f"协议响应解析失败: {resp!r}") from exc
        if not data.get("ok", False):
            raise CommunicationError(f"机械臂返回错误: {data}")
        return data

    def handshake(self) -> dict:
        return self._request({"cmd": "handshake"})

    def move_joints(self, joints: list[float], speed: float) -> dict:
        return self._request({"cmd": "move_joints", "joints": joints, "speed": speed})

    def gripper_set(self, angle: float) -> dict:
        return self._request({"cmd": "gripper_set", "angle": angle})

    def read_gripper_angle(self) -> float:
        data = self._request({"cmd": "gripper_get"})
        return float(data["angle"])

    def estop(self) -> None:
        # 急停要求最快路径，允许无响应
        try:
            self.transport.request(json.dumps({"cmd": "estop"}), timeout=0.5)
        except CommunicationError:
            logger.warning("急停指令响应异常（已发送）")


class GenericSerialProtocol(ArmProtocol):
    """真机厂商协议占位.

    机械臂型号定型后，按厂商串口文档实现以下帧格式：
    - 帧头/长度/校验（如 0xAA 0x55 + sum8/crc16）
    - 关节角目标帧（位置式！开环标定前提）
    - 夹爪角目标帧 / 夹爪角回读帧
    - 急停帧
    """

    def __init__(self, transport: Transport) -> None:
        self.transport = transport

    def handshake(self) -> dict:
        raise NotImplementedError("等待机械臂型号定型后实现厂商协议")

    def move_joints(self, joints: list[float], speed: float) -> dict:
        raise NotImplementedError("等待机械臂型号定型后实现厂商协议")

    def gripper_set(self, angle: float) -> dict:
        raise NotImplementedError("等待机械臂型号定型后实现厂商协议")

    def read_gripper_angle(self) -> float:
        raise NotImplementedError("等待机械臂型号定型后实现厂商协议")

    def estop(self) -> None:
        raise NotImplementedError("等待机械臂型号定型后实现厂商协议")
