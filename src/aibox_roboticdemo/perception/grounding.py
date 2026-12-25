"""坐标还原（Grounding）：像素坐标 -> 机械臂基座坐标.

坐标链（Eye-in-Hand + 单目 RGB + 桌面平面假设，对应评估文档第二节）：

    像素 (u, v)
      --内参 K--> 相机系归一化射线 ray_c = [(u-cx)/fx, (v-cy)/fy, 1]
      --T_base_cam--> 基座系射线 ray_b = R_base_cam @ ray_c
      --桌面平面 z=table_z--> 射线与平面求交 -> 3D 目标点 (base 系)

其中 T_base_cam = T_base_end(拍照位 FK) @ T_end_cam(手眼矩阵，标定所得)。
前提：拍照位相机俯视桌面（ray_b[2] < 0）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from aibox_roboticdemo.config.settings import IntrinsicsConfig
from aibox_roboticdemo.core.exceptions import GroundingError
from aibox_roboticdemo.utils.geometry import apply_transform, transform_inverse

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PinholeIntrinsics:
    """针孔相机内参."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_config(cls, config: IntrinsicsConfig) -> PinholeIntrinsics:
        return cls(fx=config.fx, fy=config.fy, cx=config.cx, cy=config.cy)

    def pixel_to_ray(self, u: float, v: float) -> np.ndarray:
        """像素 -> 相机系归一化方向射线（未做畸变校正，真机可加）."""
        return np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])


@dataclass(slots=True)
class GroundingService:
    """坐标还原服务：持有手眼外参与桌面平面，提供像素 -> base 系 3D 点."""

    intrinsics: PinholeIntrinsics
    # 手眼矩阵 T_end_cam：相机系 -> 末端系（标定所得；模拟模式用默认值）
    t_end_cam: np.ndarray
    # 桌面平面高度（base 系 Z，mm）
    table_z: float

    def t_base_cam(self, t_base_end: np.ndarray) -> np.ndarray:
        """由末端位姿（拍照位 FK）合成相机在 base 系下的位姿."""
        return t_base_end @ self.t_end_cam

    def pixel_to_base(
        self, u: float, v: float, t_base_end: np.ndarray
    ) -> np.ndarray:
        """像素坐标 -> 基座系 3D 点（与桌面平面求交）.

        :param t_base_end: 拍照时末端的实际位姿（开环：由指令关节角 FK 获得）
        """
        t_base_cam = self.t_base_cam(t_base_end)
        ray_c = self.intrinsics.pixel_to_ray(u, v)
        ray_b = t_base_cam[:3, :3] @ ray_c
        origin_b = t_base_cam[:3, 3]

        if ray_b[2] >= -1e-6:
            raise GroundingError(
                "视线未朝下（ray_z>=0）：请确认相机俯视桌面且拍照位姿态正确"
            )
        scale = (self.table_z - origin_b[2]) / ray_b[2]
        if scale <= 0:
            raise GroundingError("平面交点在相机后方，像素坐标非法")
        point = origin_b + scale * ray_b
        logger.debug("grounding: px=(%s,%s) -> base=(%.1f, %.1f, %.1f)", u, v, *point)
        return point

    def grasp_axis_to_base_deg(
        self, axis_deg_img: float, t_base_end: np.ndarray
    ) -> float:
        """图像系抓取朝向角 -> 基座系平面角（deg）.

        图像方向 (cos θ, sin θ, 0) 经 R_base_cam 旋转到 base 系；
        工具朝下 + 手眼无旋转（默认）时相机 y 轴与 base y 轴反向 → 角度取反。
        无关节回读的模拟运动学暂不消费该朝向（日志/结果透传），
        真机 VendorKinematics 接入后用于对齐夹爪。
        """
        t_base_cam = self.t_base_cam(t_base_end)
        rad = np.radians(axis_deg_img)
        dir_img = np.array([np.cos(rad), np.sin(rad), 0.0])
        dir_base = t_base_cam[:3, :3] @ dir_img
        return float(np.degrees(np.arctan2(dir_base[1], dir_base[0])))

    @classmethod
    def from_config(
        cls,
        intrinsics_cfg: IntrinsicsConfig,
        t_end_cam: np.ndarray | None = None,
        table_z: float = 10.0,
    ) -> GroundingService:
        """从配置构造（模拟模式默认值；真机使用标定文件加载结果）."""
        if t_end_cam is None:
            # 模拟默认手眼：相机与末端同向安装（旋转为单位阵）。
            # 末端工具朝下（见 CartesianKinematics）时，相机视线随之向下。
            from aibox_roboticdemo.utils.geometry import make_transform

            t_end_cam = make_transform()
        return cls(
            intrinsics=PinholeIntrinsics.from_config(intrinsics_cfg),
            t_end_cam=t_end_cam,
            table_z=table_z,
        )

    def board_to_base(self, t_base_end: np.ndarray, t_cam_board: np.ndarray) -> np.ndarray:
        """辅助：标定板位姿（相机系）-> base 系（标定流程使用）."""
        t_base_cam = t_base_end @ self.t_end_cam
        return t_base_cam @ t_cam_board


# 导出常用工具，方便标定模块复用
__all__ = ["GroundingService", "PinholeIntrinsics", "apply_transform", "transform_inverse"]
