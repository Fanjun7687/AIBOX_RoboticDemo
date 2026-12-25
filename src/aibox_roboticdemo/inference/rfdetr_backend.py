"""RF-DETR-Seg 推理后端（默认后端，DETR 架构实例分割）.

与 OnnxRuntimeBackend（YOLO 解码）并列的第二个 ONNX 后端，二者共用
InferenceBackend 接口，业务零改动切换（评估见 docs/双模型推理方案）。

官方导出输出契约（rfdetr 文档明确，按【名称】匹配而非形状！）：
- "dets"   = 归一化 cxcywh 框 (1,Q,4)
- "labels" = 未激活 logits (1,Q,C+1)  ← 名称有误导性，实为类别分数
- "*mask*" = 分割掩码 (1,Q,hm,wm)；"*score*" = 分数（如导出提供）

⚠ num_classes==3 陷阱：此时 logits 末维 = 3+1 = 4，与框末维相同，
按形状匹配会静默交换框与 logits（官方文档警告）。故带名称的输出
一律按名称路由，仅无名数组（单测合成场景）用形状启发。

背景槽规则（background_class_id）：
- 微调模型（连续 0-based 类别 ID，Roboflow 常规）→ -1（最后一槽为背景）
- 官方 COCO 预训练权重（稀疏 ID）→ None（全部槽位为前景）
- 旧版 background-first 关键点模型 → 0

模型导出（开发机，见 scripts/export_rfdetr.py）：
    from rfdetr import RFDETRSegNano
    model = RFDETRSegNano()
    model.export(format="onnx", output_dir="models/_export", opset_version=17)

真机 NPU 路径：优先 ONNX Runtime（+ NPU ExecutionProvider）；
MDLA 算子不兼容时退 CPU（官方实测 x86 CPU EP fp32 ≈336ms/帧、INT8 ≈246ms/帧，
边缘 Arm CPU 略慢但抓取节奏可接受）或参考 Axera rf-detr-small 方案做图切分。
"""

from __future__ import annotations

import logging

import numpy as np

from aibox_roboticdemo.core.exceptions import BackendNotReady
from aibox_roboticdemo.inference.base import InferenceBackend, RawDetection

logger = logging.getLogger(__name__)

# ImageNet 归一化参数（RF-DETR/DINOv2 预训练骨干标准预处理）
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RFDetrSegBackend(InferenceBackend):
    """RF-DETR-Seg ONNX 后端：DETR 解码（无 NMS）+ 实例分割掩码."""

    name = "rfdetr_seg"

    def __init__(
        self,
        model_path: str,
        labels: list[str],
        input_size: int = 312,
        conf_threshold: float = 0.25,
        mask_threshold: float = 0.5,
        top_k: int = 100,
        background_class_id: int | None = -1,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.labels = labels
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.mask_threshold = mask_threshold
        self.top_k = top_k
        self.background_class_id = background_class_id
        self.providers = providers or ["CPUExecutionProvider"]  # 真机可加 NPU EP
        self._session = None
        self._input_name = "input"

    def load(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise BackendNotReady(
                "onnxruntime 未安装，请执行: uv sync --extra onnx"
            ) from exc
        import os

        if not os.path.exists(self.model_path):
            raise BackendNotReady(
                f"RF-DETR-Seg 模型不存在: {self.model_path}\n"
                "请先导出模型（scripts/export_rfdetr.py）"
                "或用 --simulate / backend=mock 走模拟链路"
            )
        logger.info(
            "加载 RF-DETR-Seg 模型: %s (input=%d providers=%s)",
            self.model_path, self.input_size, self.providers,
        )
        self._session = ort.InferenceSession(
            self.model_path, providers=self.providers
        )
        self._input_name = self._session.get_inputs()[0].name
        logger.info(
            "模型输出布局: %s",
            [(o.name, o.shape) for o in self._session.get_outputs()],
        )

    def infer(self, frame: np.ndarray) -> list[RawDetection]:
        if self._session is None:
            raise BackendNotReady("RF-DETR-Seg 模型未加载，请先调用 load()")
        blob = self._preprocess(frame)
        outs = self._session.run(None, {self._input_name: blob})
        # 官方文档要求：按名称匹配输出（形状在 num_classes==3 时有歧义）
        names = [o.name for o in self._session.get_outputs()]
        outputs = dict(zip(names, outs)) if all(names) else outs
        raw = decode_rfdetr_outputs(
            outputs,
            labels=self.labels,
            input_size=self.input_size,
            conf_threshold=self.conf_threshold,
            mask_threshold=self.mask_threshold,
            top_k=self.top_k,
            background_class_id=self.background_class_id,
        )
        h, w = frame.shape[:2]
        return [
            _map_to_frame(label, score, xyxy, mask, self.input_size, w, h)
            for label, score, xyxy, mask in raw
        ]

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """BGR HWC -> RGB 1x3xSxS float32，ImageNet 归一化（与官方 predict 一致）."""
        import cv2

        resized = cv2.resize(frame, (self.input_size, self.input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - _MEAN) / _STD
        return rgb.transpose(2, 0, 1)[None].astype(np.float32)


# ---------------------------------------------------------------------------
# 解码与坐标映射（独立纯函数，便于脱离 onnxruntime 做单元测试）
# ---------------------------------------------------------------------------


def decode_rfdetr_outputs(
    outputs: list[np.ndarray] | dict[str, np.ndarray],
    labels: list[str],
    input_size: int,
    conf_threshold: float,
    mask_threshold: float = 0.5,
    top_k: int = 100,
    background_class_id: int | None = None,
) -> list[tuple[str | None, float, np.ndarray, np.ndarray | None]]:
    """解码 RF-DETR 输出为 (label, score, xyxy_input, mask_input) 列表.

    dict 输入（真机路径）：按【名称】路由（官方契约，见模块 docstring）；
    list 输入（单测合成场景）：按形状启发识别。
    返回的 label 为 None 表示背景/未知类；mask 为输入分辨率 bool 图。
    """

    def name_of(c: int | None) -> str | None:
        if c is None or not (0 <= c < len(labels)):
            return None
        return labels[c]

    if isinstance(outputs, dict):
        logits, boxes, masks, scores_out, labels_out = _classify_by_name(outputs)
    else:
        arrays = [np.asarray(o) for o in outputs]
        if not arrays:
            raise BackendNotReady("模型无输出")
        logits, boxes, masks, scores_out, labels_out = _classify_by_shape(arrays)

    if logits is not None:
        return _decode_detr(
            logits, boxes, masks, input_size, conf_threshold,
            mask_threshold, top_k, name_of, background_class_id,
        )
    if boxes is not None and labels_out is not None:
        return _decode_detached(
            boxes, masks, labels_out, scores_out, input_size,
            conf_threshold, mask_threshold, top_k, name_of,
        )
    raise BackendNotReady(
        f"无法识别 RF-DETR 输出（logits 或 dets+labels 缺失），"
        f"输入: {outputs if not isinstance(outputs, dict) else list(outputs.keys())}"
    )


def _classify_by_name(
    outputs: dict[str, np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """按输出名称路由（官方导出契约；名称优先于形状，见 num_classes==3 陷阱）."""
    logits = boxes = masks = scores_out = labels_out = None
    for name, o in outputs.items():
        n = str(name).lower()
        if "mask" in n:
            masks = o
        elif "det" in n or "box" in n:
            boxes = o if o.ndim == 3 and o.shape[-1] == 4 else o.reshape(
                o.shape[0], o.shape[1], 4
            )
        elif "logit" in n or "label" in n:
            logits = o  # 官方导出 "labels" 实为未激活 logits
        elif "score" in n:
            scores_out = o
        elif np.issubdtype(o.dtype, np.integer):
            labels_out = o.reshape(o.shape[0], -1)
        else:
            logger.warning("未识别的输出名 %s (shape=%s)，已忽略", name, o.shape)
    return logits, boxes, masks, scores_out, labels_out


def _classify_by_shape(
    arrays: list[np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """按形状启发识别（仅用于无名称的合成数组，如单元测试）.

    顺序敏感：先 boxes（末维=4）后 logits（末维>=2）。
    注意：num_classes==3 时 logits 末维也是 4，此路径存在歧义——
    真机一律走 _classify_by_name。
    """
    logits = boxes = masks = scores_out = labels_out = None
    for o in arrays:
        if o.ndim == 4 and o.shape[-1] == 2 and o.shape[-2] == 2:
            boxes = o.reshape(o.shape[0], o.shape[1], 4)  # (1,Q,2,2) -> (1,Q,4)
        elif o.ndim == 4:
            masks = o  # (1, Q, hm, wm)
        elif o.ndim == 3 and o.shape[-1] == 4 and boxes is None:
            boxes = o
        elif o.ndim == 3 and o.shape[-1] >= 2 and logits is None:
            logits = o  # 类别分数 (1,Q,C)：自定义微调类数可 <5
        elif np.issubdtype(o.dtype, np.integer):
            labels_out = o.reshape(o.shape[0], -1)  # (1,Q) 或 (1,Q,1)
        elif o.ndim <= 3 and o.shape[-1] == 1:
            scores_out = o.reshape(o.shape[0], -1)  # (1,Q) 或 (1,Q,1)
        elif o.ndim == 2:
            scores_out = o
        else:
            raise BackendNotReady(f"无法识别的模型输出形状: {o.shape}")
    return logits, boxes, masks, scores_out, labels_out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定 sigmoid（logits clip 到 [-88, 88]，与官方参考实现一致）."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))


def _decode_detr(
    logits: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray | None,
    input_size: int,
    conf_threshold: float,
    mask_threshold: float,
    top_k: int,
    name_of,
    background_class_id: int | None,
) -> list[tuple[str | None, float, np.ndarray, np.ndarray | None]]:
    """DINO/RF-DETR 头解码：sigmoid 展平 top-k（一对一定义，无 NMS）.

    background_class_id 非 None 时剔除该槽位（微调模型最后一槽为背景），
    类别 ID 保持原槽位编号映射到 labels 表。
    """
    if boxes is None:
        raise BackendNotReady("解码需要 boxes/dets 输出，模型未提供")
    raw = logits.reshape(logits.shape[0], logits.shape[1], -1)[0]  # (Q, S)
    slots = np.arange(raw.shape[-1])
    if background_class_id is not None:
        bg = int(background_class_id) % raw.shape[-1]
        keep = slots != bg
        raw = raw[:, keep]
        slots = slots[keep]
        if raw.shape[-1] == 0:
            raise BackendNotReady("背景槽剔除非法：所有类别槽均被剔除")

    n_fg = raw.shape[-1]
    prob = _sigmoid(raw).reshape(-1)  # (Q*n_fg,)
    k = min(top_k, prob.size)
    idx = np.argpartition(prob, -k)[-k:]
    idx = idx[np.argsort(prob[idx])[::-1]]

    results: list[tuple[str | None, float, np.ndarray, np.ndarray | None]] = []
    for flat in idx:
        score = float(prob[flat])
        if score < conf_threshold:
            break
        q, fg = divmod(int(flat), n_fg)
        c = int(slots[fg])
        xyxy = _cxcywh_to_xyxy(boxes[0, q], input_size)
        mask = _extract_mask(masks, q, input_size, mask_threshold)
        results.append((name_of(c), score, xyxy, mask))
    return results


def _decode_detached(
    boxes: np.ndarray,
    masks: np.ndarray | None,
    labels_out: np.ndarray,
    scores_out: np.ndarray | None,
    input_size: int,
    conf_threshold: float,
    mask_threshold: float,
    top_k: int,
    name_of,
) -> list[tuple[str | None, float, np.ndarray, np.ndarray | None]]:
    """解码「dets + 整数 labels」布局（假设性导出：labels 为类别 ID 而非 logits）."""
    dets = boxes[0]
    lab = labels_out[0]
    scores = (
        scores_out[0] if scores_out is not None else np.ones(len(dets), dtype=float)
    )
    results: list[tuple[str | None, float, np.ndarray, np.ndarray | None]] = []
    for i in range(min(len(dets), top_k)):
        score = float(scores[i])
        if score < conf_threshold:
            continue
        xyxy = np.asarray(dets[i], dtype=float)
        mask = _extract_mask(masks, i, input_size, mask_threshold)
        results.append((name_of(int(lab[i])), score, xyxy, mask))
    return results


def _cxcywh_to_xyxy(box: np.ndarray, input_size: int) -> np.ndarray:
    """归一化 cxcywh -> 输入分辨率 xyxy."""
    cx, cy, w, h = (float(v) for v in box)
    return np.array(
        [
            (cx - w / 2) * input_size,
            (cy - h / 2) * input_size,
            (cx + w / 2) * input_size,
            (cy + h / 2) * input_size,
        ]
    )


def _extract_mask(
    masks: np.ndarray | None, query: int, input_size: int, threshold: float
) -> np.ndarray | None:
    """取第 query 个掩码并上采样到输入分辨率（bilinear + 阈值化）."""
    if masks is None:
        return None
    m = np.asarray(masks[0, query], dtype=np.float32)
    if m.ndim != 2:  # 兼容展平的掩码输出
        side = int(m.size**0.5)
        m = m.reshape(side, side)
    if m.shape != (input_size, input_size):
        import cv2

        m = cv2.resize(m, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    return m >= threshold


def _map_to_frame(
    label: str | None,
    score: float,
    xyxy_input: np.ndarray,
    mask_input: np.ndarray | None,
    input_size: int,
    frame_w: int,
    frame_h: int,
) -> RawDetection:
    """输入分辨率结果 -> 原帧分辨率（bbox 线性映射，掩码裁剪区域缩放回填）."""
    sx, sy = frame_w / input_size, frame_h / input_size
    x1 = float(np.clip(xyxy_input[0] * sx, 0, frame_w))
    y1 = float(np.clip(xyxy_input[1] * sy, 0, frame_h))
    x2 = float(np.clip(xyxy_input[2] * sx, 0, frame_w))
    y2 = float(np.clip(xyxy_input[3] * sy, 0, frame_h))

    mask = None
    if mask_input is not None:
        import cv2

        ix1, iy1 = max(int(xyxy_input[0]), 0), max(int(xyxy_input[1]), 0)
        ix2 = min(int(xyxy_input[2]), input_size)
        iy2 = min(int(xyxy_input[3]), input_size)
        if ix2 > ix1 and iy2 > iy1:
            crop = mask_input[iy1:iy2, ix1:ix2]
            fx1, fy1 = int(x1), int(y1)
            fw, fh = int(x2) - fx1, int(y2) - fy1
            if fw > 0 and fh > 0:
                mask = np.zeros((frame_h, frame_w), dtype=bool)
                mask[fy1 : fy1 + fh, fx1 : fx1 + fw] = cv2.resize(
                    crop.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST
                ).astype(bool)

    return RawDetection(
        name=label if label is not None else "unknown",
        score=score,
        x1=x1, y1=y1, x2=x2, y2=y2,
        mask=mask,
    )
