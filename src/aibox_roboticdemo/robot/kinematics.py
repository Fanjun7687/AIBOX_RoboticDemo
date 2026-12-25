"""运动学抽象.

- Kinematics: fk/ik 接口（fk: 关节角 -> 末端位姿；ik: 末端位姿 -> 关节角）
- CartesianKinematics: 模拟实现——关节向量即 [x, y, z] 目标（mm），
  末端姿态固定为绕 X 转 180°（工具竖直向下）
- 真机接入点：机械臂定型后实现 VendorKinematics（厂商 IK/SDK 或 DH 参数 FK）
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from aibox_roboticdemo.core.exceptions import IKError
from aibox_roboticdemo.utils.geometry import make_transform, rot_x


class Kinematics(ABC):
    """运动学接口（关节向量由具体机型定义）."""

    @abstractmethod
    def fk(self, joints: list[float]) -> np.ndarray:
        """正运动学：关节角 -> 末端位姿 T_base_end (4x4)."""

    @abstractmethod
    def ik(self, t_base_end: np.ndarray) -> list[float]:
        """逆运动学：末端位姿 -> 关节角（开环控制用）."""


class CartesianKinematics(Kinematics):
    """模拟运动学：joints = [x, y, z]（mm），姿态固定工具朝下.

    仅用于无硬件开发/测试；位置语义直观，便于联调 Harness/抓取流程。
    """

    def __init__(self, tool_down: bool = True) -> None:
        self._r = rot_x(180.0) if tool_down else np.eye(3)

    def fk(self, joints: list[float]) -> np.ndarray:
        x, y, z = joints[0], joints[1], joints[2]
        return make_transform(r=self._r, t=np.array([x, y, z]))

    def ik(self, t_base_end: np.ndarray) -> list[float]:
        return [float(t_base_end[0, 3]), float(t_base_end[1, 3]), float(t_base_end[2, 3])]


def create_kinematics(config) -> Kinematics:
    """按配置创建运动学实例."""
    if config.kind == "cartesian":
        return CartesianKinematics()
    raise IKError(
        f"运动学类型 {config.kind!r} 尚未接入：机械臂型号定型后实现 VendorKinematics"
    )
