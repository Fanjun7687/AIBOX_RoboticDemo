"""夹爪控制（角度可回读 → 抓取成功双信号判定之一）.

判定逻辑（评估文档 v1.2）：
- 下发闭合指令（closed_angle）后回读实际角度
- 实际角 >= closed_angle + hold_margin ⇒ 未完全闭合 ⇒ 爪中有物
- 实际角 <  closed_angle + hold_margin ⇒ 完全闭合 ⇒ 夹空
另一信号：抬升后拍照交 VLM 复核（agent 层组合）。
"""

from __future__ import annotations

import logging

from aibox_roboticdemo.comm.protocol import ArmProtocol
from aibox_roboticdemo.config.settings import GripperConfig

logger = logging.getLogger(__name__)


class Gripper:
    """夹爪：open / close / read_angle / is_holding."""

    def __init__(self, protocol: ArmProtocol, config: GripperConfig) -> None:
        self.protocol = protocol
        self.config = config

    def open(self) -> float:
        """张开夹爪，返回回读角度."""
        self.protocol.gripper_set(self.config.open_angle)
        angle = self.protocol.read_gripper_angle()
        logger.info("夹爪张开 -> %.1f°", angle)
        return angle

    def close(self, angle: float | None = None) -> float:
        """闭合夹爪，返回回读角度."""
        target = self.config.closed_angle if angle is None else angle
        self.protocol.gripper_set(target)
        readback = self.protocol.read_gripper_angle()
        logger.info("夹爪闭合(目标 %.1f°) -> 实际 %.1f°", target, readback)
        return readback

    def read_angle(self) -> float:
        """回读夹爪当前角度."""
        return self.protocol.read_gripper_angle()

    def is_holding(self) -> bool:
        """抓取判定：闭合指令后未到达完全闭合角 ⇒ 夹住物体."""
        angle = self.read_angle()
        threshold = self.config.closed_angle + self.config.hold_margin
        holding = angle >= threshold
        logger.info("抓取判定: angle=%.1f° threshold=%.1f° -> %s", angle, threshold, holding)
        return holding
