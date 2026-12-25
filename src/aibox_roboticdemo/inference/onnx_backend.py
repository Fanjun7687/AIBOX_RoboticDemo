"""ONNX Runtime 推理后端（主线后端，跑在 Genio NPU 上）.

说明：
- 需要 uv sync --extra onnx 安装 onnxruntime
- 参考实现面向 YOLOv8/11 导出的 ONNX（输出 [1, 4+nc, N] 或转置等价）
- 真机部署时按 AIBOX 提供的 NPU 执行提供者调整（如 NPU ExecutionProvider）
"""

from __future__ import annotations

import logging

import numpy as np

from aibox_roboticdemo.core.exceptions import BackendNotReady
from aibox_roboticdemo.inference.base import InferenceBackend, RawDetection

logger = logging.getLogger(__name__)


class OnnxRuntimeBackend(InferenceBackend):
    """ONNX Runtime 后端：加载 onnx 模型并做 YOLO 风格解码."""

    name = "onnx"

    def __init__(
        self,
        model_path: str,
        labels: list[str],
        input_size: int = 640,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.labels = labels
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.providers = providers or ["CPUExecutionProvider"]
        self._session = None
        self._input_name = "images"

    def load(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise BackendNotReady(
                "onnxruntime 未安装，请执行: uv sync --extra onnx"
            ) from exc
        logger.info("加载 ONNX 模型: %s (providers=%s)", self.model_path, self.providers)
        self._session = ort.InferenceSession(
            self.model_path, providers=self.providers
        )
        self._input_name = self._session.get_inputs()[0].name

    def infer(self, frame: np.ndarray) -> list[RawDetection]:
        if self._session is None:
            raise BackendNotReady("ONNX 模型未加载，请先调用 load()")
        blob = self._preprocess(frame)
        output = self._session.run(None, {self._input_name: blob})[0]
        return self._decode(output, frame.shape[1], frame.shape[0])

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """BGR HWC -> RGB 1x3xSxS float32（简化：直接缩放，真机可换 letterbox）."""
        import cv2

        resized = cv2.resize(frame, (self.input_size, self.input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    def _decode(self, output: np.ndarray, width: int, height: int) -> list[RawDetection]:
        """解码 YOLO 输出并做 NMS，坐标映射回原图."""
        preds = np.asarray(output)
        if preds.ndim == 3:
            preds = preds[0]
        if preds.shape[0] < preds.shape[1]:  # [4+nc, N] -> [N, 4+nc]
            preds = preds.T

        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = scores_all.argmax(axis=1)
        scores = scores_all.max(axis=1)

        keep = scores >= self.conf_threshold
        boxes_xywh, scores, class_ids = (
            boxes_xywh[keep],
            scores[keep],
            class_ids[keep],
        )
        if len(scores) == 0:
            return []

        # xywh(输入图) -> xyxy(原图)
        scale_x, scale_y = width / self.input_size, height / self.input_size
        xyxy = np.empty_like(boxes_xywh)
        xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2) * scale_x
        xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2) * scale_y
        xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2) * scale_x
        xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2) * scale_y

        indices = cv2_nms(xyxy, scores, self.nms_threshold)
        results: list[RawDetection] = []
        for i in indices:
            label = self.labels[class_ids[i]] if class_ids[i] < len(self.labels) else str(class_ids[i])
            x1, y1, x2, y2 = xyxy[i]
            results.append(RawDetection(label, float(scores[i]), x1, y1, x2, y2))
        return results


def cv2_nms(boxes_xyxy: np.ndarray, scores: np.ndarray, nms_threshold: float) -> list[int]:
    """NMS（cv2.dnn.NMSBoxes 包装，单独拆出便于测试）."""
    import cv2

    boxes_xywh = boxes_xyxy.copy()
    boxes_xywh[:, 2] -= boxes_xywh[:, 0]
    boxes_xywh[:, 3] -= boxes_xywh[:, 1]
    indices = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(), scores.tolist(), 0.0, nms_threshold
    )
    return [int(i) for i in np.array(indices).reshape(-1)]
