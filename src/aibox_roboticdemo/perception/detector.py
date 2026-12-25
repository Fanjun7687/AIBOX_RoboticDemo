"""目标检测封装（RF-DETR-Seg / YOLO，底层走可插拔 InferenceBackend）.

职责边界（评估文档第二节）：专用检测模型负责精确像素定位，VLM 不负责数坐标。

定位策略（v0.3 双模型方案）：
- 分割后端（rfdetr_seg/mock）返回实例掩码 → 掩码质心定位（遮挡/出画时比
  bbox 中心更稳）+ PCA 短轴方向 = 夹爪开合朝向
- 检测-only 后端（onnx/ccs1）→ 回退 bbox 中心定位，朝向未知
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from aibox_roboticdemo.core.exceptions import PerceptionError
from aibox_roboticdemo.inference import InferenceBackend
from aibox_roboticdemo.perception.camera import Camera

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Detection:
    """单个检测结果（像素坐标，可带实例掩码）."""

    name: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    mask: np.ndarray | None = None

    @property
    def center_px(self) -> tuple[int, int]:
        """bbox 中心像素 (u, v) —— 无掩码时的定位兜底."""
        return int((self.x1 + self.x2) / 2), int((self.y1 + self.y2) / 2)

    @property
    def mask_area(self) -> int:
        """掩码像素面积（无掩码返回 0）."""
        return int(self.mask.sum()) if self.mask is not None else 0

    def locate_px(self) -> tuple[int, int]:
        """抓取定位点：优先掩码质心，无掩码回退 bbox 中心."""
        centroid = self.mask_centroid_px()
        return centroid if centroid is not None else self.center_px

    def mask_centroid_px(self) -> tuple[int, int] | None:
        """掩码质心 (u, v)；无掩码或空掩码返回 None."""
        if self.mask is None:
            return None
        vs, us = np.nonzero(self.mask)  # nonzero 返回 (row=v, col=u)
        if len(us) == 0:
            return None
        return int(us.mean()), int(vs.mean())

    def grasp_axis_deg(self) -> float | None:
        """夹爪开合方向（掩码 PCA 短轴，图像系角度，deg，[-90, 90)）.

        图像系约定：0° = +x（水平向右），90° = +y（竖直向下）；
        长条物体时短轴即夹爪开合方向，避免顺长轴夹取。无掩码返回 None。
        """
        if self.mask is None:
            return None
        vs, us = np.nonzero(self.mask)
        if len(us) < 3:
            return None
        u = us.astype(np.float64) - us.mean()
        v = vs.astype(np.float64) - vs.mean()
        # 2x2 协方差矩阵的特征分解（解析解，避免 np.linalg.eigh 开销差异）
        cuu, cvv, cuv = (u * u).mean(), (v * v).mean(), (u * v).mean()
        tr, det = cuu + cvv, cuu * cvv - cuv * cuv
        disc = max(tr * tr / 4 - det, 0.0)
        lam_major = tr / 2 + disc**0.5
        lam_minor = tr / 2 - disc**0.5
        if lam_major <= 1e-9:
            return 0.0  # 近似圆形掩码：方向无意义，返回 0°
        # 主轴方向：协方差矩阵与 lam_major 的特征向量；短轴与其正交
        if abs(cuv) > 1e-9:
            dx, dy = lam_major - cvv, cuv
        else:
            # 对角协方差：轴与坐标轴对齐，长轴在方差更大的方向
            dx, dy = (1.0, 0.0) if cuu >= cvv else (0.0, 1.0)
        # 短轴 = 主轴旋转 90°
        minor_u, minor_v = -dy, dx
        angle = float(np.degrees(np.arctan2(minor_v, minor_u)))
        # 归一化到 [-90, 90)：夹爪开合方向无正负之分
        if angle >= 90.0:
            angle -= 180.0
        elif angle < -90.0:
            angle += 180.0
        return angle


class Detector:
    """检测器：对一帧图像推理并按目标名过滤."""

    def __init__(self, backend: InferenceBackend, conf_threshold: float = 0.25) -> None:
        self.backend = backend
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray, target: str | None = None) -> list[Detection]:
        """检测帧内物体；target 非空时仅返回名称包含 target 的结果."""
        results = self.backend.infer(frame)
        detections = [
            Detection(r.name, r.score, r.x1, r.y1, r.x2, r.y2, r.mask)
            for r in results
            if r.score >= self.conf_threshold
        ]
        if target is not None:
            detections = [d for d in detections if target in d.name]
        logger.debug("检测到 %s 个目标 (target=%s)", len(detections), target)
        return detections

    def detect_one(self, frame: np.ndarray, target: str) -> Detection:
        """检测唯一目标；找不到/多个歧义时抛异常."""
        hits = self.detect(frame, target)
        if not hits:
            raise PerceptionError(f"未检测到目标: {target}")
        return max(hits, key=lambda d: d.score)

    def capture_and_detect(self, camera: Camera, target: str) -> tuple[Detection, np.ndarray]:
        """拍照 + 检测一步完成（拍照位使用）."""
        frame = camera.read()
        if frame is None:
            raise PerceptionError("相机未就绪，读取帧失败")
        return self.detect_one(frame, target), frame
