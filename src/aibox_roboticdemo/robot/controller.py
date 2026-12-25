"""机器人控制器（位置式指令，开环位姿）.

功能边界（评估文档 v1.2 已确认）：
- 串口接收运动指令（位置式：关节角/位姿目标）
- 末端夹爪角度可回读
- 关节角回读未知 ⇒ get_tcp_pose 用「指令关节角 FK」开环计算
- 所有运动经过 SafetyHarness 校验（fail-closed）
"""

from __future__ import annotations

import logging

import numpy as np

from aibox_roboticdemo.agent.harness import SafetyHarness
from aibox_roboticdemo.comm.protocol import ArmProtocol
from aibox_roboticdemo.config.settings import ArmConfig
from aibox_roboticdemo.core.exceptions import RobotControlError
from aibox_roboticdemo.robot.kinematics import Kinematics

logger = logging.getLogger(__name__)


class RobotController:
    """机械臂控制器：connect / move_joints / observe / tcp_pose / estop."""

    def __init__(
        self,
        config: ArmConfig,
        protocol: ArmProtocol,
        kinematics: Kinematics,
        harness: SafetyHarness,
    ) -> None:
        self.config = config
        self.protocol = protocol
        self.kinematics = kinematics
        self.harness = harness
        self._connected = False
        self._last_joints: list[float] | None = None

    def connect(self) -> None:
        """连接机械臂（握手）."""
        logger.info("连接机械臂 (%s) ...", self.config.protocol)
        self.protocol.handshake()
        self._connected = True

    @property
    def connected(self) -> bool:
        return self._connected

    def move_joints(self, joints: list[float], speed: float | None = None) -> np.ndarray:
        """运动到关节目标（先过 Harness 校验，fail-closed）.

        :return: 目标位姿 T_base_end（开环：由指令值 FK 计算）
        """
        if not self._connected:
            raise RobotControlError("机械臂未连接，请先 connect()")
        speed = speed if speed is not None else self.config.max_speed

        self.harness.check_joints(joints)
        target_pose = self.kinematics.fk(joints)
        self.harness.check_pose(target_pose)
        if self._last_joints is not None:
            self.harness.check_step(self.kinematics.fk(self._last_joints), target_pose)

        self.protocol.move_joints(list(joints), speed)
        self._last_joints = list(joints)
        logger.info("move_joints -> %s (speed=%.1f)", joints, speed)
        return target_pose

    def move_to(self, t_base_end: np.ndarray) -> np.ndarray:
        """运动到位姿目标（经 IK 转关节角，开环）."""
        joints = self.kinematics.ik(t_base_end)
        return self.move_joints(joints)

    def observe(self) -> np.ndarray:
        """移动到固定拍照位（Eye-in-Hand 坐标链的前提），返回末端位姿."""
        logger.info("移动到拍照位 %s", self.config.observe_pose)
        return self.move_joints(list(self.config.observe_pose))

    def tcp_pose(self) -> np.ndarray:
        """当前末端位姿（开环：指令关节角 FK；无关节回读）."""
        if self._last_joints is None:
            raise RobotControlError("尚无运动指令，无法推算末端位姿")
        return self.kinematics.fk(self._last_joints)

    def estop(self) -> None:
        """急停."""
        logger.warning("机械臂急停！")
        self.protocol.estop()

    def disconnect(self) -> None:
        self._connected = False
        logger.info("机械臂已断开")
