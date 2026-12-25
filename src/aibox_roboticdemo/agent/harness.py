"""SafetyHarness：安全校验（fail-closed）.

职责（评估文档 R7）：
- 工作空间包围盒校验（base 系 XYZ 上下限）
- 关节限位校验
- 相邻路径点步长校验（防瞬移/超速）
- 任一校验失败抛 SafetyViolation，调用方必须中止运动（fail-closed）

注意：无关节回读 ⇒ 无法监测实际位姿，Harness 只能校验「指令轨迹」；
配合速度上限与串口急停兜底。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from aibox_roboticdemo.config.settings import SafetyConfig
from aibox_roboticdemo.core.exceptions import SafetyViolation

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SafetyReport:
    """一次校验的结果摘要（日志/调试用）."""

    passed: bool
    reason: str = ""


@dataclass(slots=True)
class SafetyHarness:
    """轨迹与位姿安全校验器."""

    config: SafetyConfig
    joint_limits: list[list[float]] = field(default_factory=list)

    def check_pose(self, t_base_end: np.ndarray) -> SafetyReport:
        """校验末端位姿是否在工作空间内."""
        p = t_base_end[:3, 3]
        lo = np.asarray(self.config.workspace_min, dtype=float)
        hi = np.asarray(self.config.workspace_max, dtype=float)
        if np.any(p < lo) or np.any(p > hi):
            raise SafetyViolation(
                f"末端位姿超出工作空间: pos=({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) "
                f"允许范围 min={lo.tolist()} max={hi.tolist()}"
            )
        return SafetyReport(True)

    def check_joints(self, joints: list[float]) -> SafetyReport:
        """校验关节角是否在限位内."""
        if not self.joint_limits:
            return SafetyReport(True)
        if len(joints) > len(self.joint_limits):
            raise SafetyViolation(
                f"关节数不匹配: 收到 {len(joints)} 轴, 限位表 {len(self.joint_limits)} 轴"
            )
        for i, (angle, (lo, hi)) in enumerate(zip(joints, self.joint_limits)):
            if not (lo <= angle <= hi):
                raise SafetyViolation(
                    f"关节 {i} 超限位: {angle:.1f} 不在 [{lo}, {hi}]"
                )
        return SafetyReport(True)

    def check_step(self, prev_pose: np.ndarray, next_pose: np.ndarray) -> SafetyReport:
        """校验相邻路径点直线距离（防瞬移，配合速度上限）."""
        dist = float(np.linalg.norm(next_pose[:3, 3] - prev_pose[:3, 3]))
        if dist > self.config.max_step:
            raise SafetyViolation(
                f"路径点步长超限: {dist:.0f}mm > max {self.config.max_step:.0f}mm"
            )
        return SafetyReport(True)

    def approve_path(self, poses: list[np.ndarray]) -> list[np.ndarray]:
        """校验整条路径（逐点 + 逐步），任一失败整体拒绝（fail-closed）."""
        prev: np.ndarray | None = None
        for i, pose in enumerate(poses):
            self.check_pose(pose)
            if prev is not None:
                self.check_step(prev, pose)
            prev = pose
        logger.info("路径校验通过: %d 个路径点", len(poses))
        return poses
