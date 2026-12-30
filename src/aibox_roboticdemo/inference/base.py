"""推理后端抽象。

设计要点（对应可行性评估 v1.3）：
- 主线推理全部走 Genio SoC NPU（ONNX Runtime / TFLite 路径）
- CCS-1 作为可选增强后端，SDK 未获取前不可用（BackendNotReady）
- 业务代码只依赖 InferenceBackend 接口，切换后端零改动
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from aibox_roboticdemo.core.exceptions import BackendNotReady


@dataclass(slots=True)
class RawDetection:
    """后端原始检测结果（像素坐标，frame 内）.

    mask: 实例分割掩码（bool, shape=(H,W)，与输入帧同分辨率）；检测-only 后端为 None。
    """

    name: str
    score: float
    # xyxy，单位像素
    x1: float
    y1: float
    x2: float
    y2: float
    mask: np.ndarray | None = None


class InferenceBackend(ABC):
    """推理后端接口：加载模型并对单帧图像推理.

    单位约定：输入 BGR ndarray (H,W,3)，输出像素坐标。
    """

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """加载模型（后端实现决定是否惰性）."""

    @abstractmethod
    def infer(self, frame: np.ndarray) -> list[RawDetection]:
        """对一帧图像推理，返回检测列表."""


class MockBackend(InferenceBackend):
    """模拟后端：返回固定检测框 + 合成椭圆掩码，用于无硬件开发与测试.

    框位置按归一化坐标 (cx, cy, w, h) 定义，随帧尺寸缩放；
    掩码为 bbox 内切椭圆（质心=bbox 中心，PCA 短轴=短边方向），保证联调确定性。
    """

    name = "mock"

    # (label, cx, cy, w, h) 归一化坐标
    FIXED_DETECTIONS: list[tuple[str, float, float, float, float]] = [
        ("红色方块", 0.55, 0.45, 0.10, 0.14),
        ("蓝色方块", 0.35, 0.62, 0.09, 0.13),
        ("绿色方块", 0.30, 0.30, 0.09, 0.13),
        ("原木方块", 0.48, 0.62, 0.09, 0.13),
        ("盒子", 0.75, 0.35, 0.18, 0.16),
    ]

    def __init__(self, score: float = 0.91) -> None:
        self.score = score
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def infer(self, frame: np.ndarray) -> list[RawDetection]:
        if not self._loaded:
            raise BackendNotReady("MockBackend 未加载，请先调用 load()")
        h, w = frame.shape[:2]
        results: list[RawDetection] = []
        for label, cx, cy, bw, bh in self.FIXED_DETECTIONS:
            x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            mask = self._ellipse_mask(frame.shape, x1, y1, x2, y2)
            results.append(RawDetection(label, self.score, x1, y1, x2, y2, mask))
        return results

    @staticmethod
    def _ellipse_mask(frame_shape: tuple, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        """bbox 内切椭圆掩码（质心=框中心，主轴沿长边）."""
        h, w = frame_shape[:2]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ax = max((x2 - x1) / 2 * 0.9, 1.0)
        ay = max((y2 - y1) / 2 * 0.9, 1.0)
        yy, xx = np.ogrid[:h, :w]
        return (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2) <= 1.0
