"""几何工具：旋转矩阵、齐次变换。

约定（全项目统一）：
- 距离单位：毫米（mm）
- 角度单位：度（deg）
- 位姿用 4x4 齐次矩阵表示，命名 T_child_parent 表示 child 坐标系在 parent 坐标系下的位姿
"""

from __future__ import annotations

import numpy as np


def rot_x(angle_deg: float) -> np.ndarray:
    """绕 X 轴旋转矩阵."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(angle_deg: float) -> np.ndarray:
    """绕 Y 轴旋转矩阵."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(angle_deg: float) -> np.ndarray:
    """绕 Z 轴旋转矩阵."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def make_transform(r: np.ndarray | None = None, t: np.ndarray | None = None) -> np.ndarray:
    """由旋转矩阵与平移向量构造 4x4 齐次变换."""
    result = np.eye(4)
    if r is not None:
        result[:3, :3] = r
    if t is not None:
        result[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return result


def transform_inverse(transform: np.ndarray) -> np.ndarray:
    """齐次变换求逆（利用正交旋转性质，比通用矩阵求逆更稳定）."""
    result = np.eye(4)
    r = transform[:3, :3]
    result[:3, :3] = r.T
    result[:3, 3] = -r.T @ transform[:3, 3]
    return result


def apply_transform(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    """将 3D 点从一个坐标系变换到另一坐标系."""
    return transform[:3, :3] @ np.asarray(point, dtype=float) + transform[:3, 3]
