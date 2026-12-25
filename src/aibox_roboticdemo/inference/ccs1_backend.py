"""CCS-1 推理后端（占位实现）.

状态（对应可行性评估 v1.3）：原粒 CCS-1 SDK 当前未获取，此为非阻塞增强项。
SDK 到位后在此实现 load/infer（驱动 + 模型转换工具链 + 推理 runtime API 三件套）。
"""

from __future__ import annotations

import numpy as np

from aibox_roboticdemo.core.exceptions import BackendNotReady
from aibox_roboticdemo.inference.base import InferenceBackend, RawDetection


class Ccs1Backend(InferenceBackend):
    """CCS-1 后端占位：SDK 获取前所有调用抛出 BackendNotReady."""

    name = "ccs1"

    def __init__(self, model_path: str = "", labels: list[str] | None = None) -> None:
        self.model_path = model_path
        self.labels = labels or []

    def load(self) -> None:
        raise BackendNotReady(
            "CCS-1 SDK 未获取：需向 AIBOX 供应商/原粒半导体索取 "
            "(Ubuntu 驱动 + 模型转换工具链 + 推理 runtime API)，"
            "验收标准：驱动装上 + YOLO 示例跑通 + 算子覆盖"
        )

    def infer(self, frame: np.ndarray) -> list[RawDetection]:
        raise BackendNotReady("CCS-1 SDK 未获取，无法推理（主线请使用 onnx/mock 后端）")
