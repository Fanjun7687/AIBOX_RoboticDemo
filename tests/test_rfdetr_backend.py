"""RF-DETR-Seg 后端测试：合成输出解码（双布局）+ 坐标/掩码映射.

不依赖 onnxruntime 与真实模型——直接测 decode_rfdetr_outputs 纯函数，
验证真实模型到位后解码路径的正确性（格式契约）。
"""

import numpy as np
import pytest

from aibox_roboticdemo.config.settings import InferenceConfig
from aibox_roboticdemo.core.exceptions import BackendNotReady
from aibox_roboticdemo.inference import create_backend
from aibox_roboticdemo.inference.rfdetr_backend import (
    RFDetrSegBackend,
    _map_to_frame,
    decode_rfdetr_outputs,
)

LABELS = ["红色方块", "蓝色方块", "盒子"]
SIZE = 128


def _synthetic_layout_a() -> list[np.ndarray]:
    """Layout A：logits(1,Q,C) + boxes cxcywh 归一化 + masks(1,Q,16,16)."""
    q, c = 6, len(LABELS)
    logits = np.full((1, q, c), -10.0, dtype=np.float32)
    logits[0, 2, 1] = 4.0  # query2 / 蓝色方块，sigmoid≈0.982
    boxes = np.full((1, q, 4), 0.5, dtype=np.float32)  # 中心方块
    boxes[0, 2] = [0.5, 0.5, 0.5, 0.5]
    masks = np.full((1, q, 16, 16), -5.0, dtype=np.float32)
    masks[0, 2, 4:12, 4:12] = 5.0  # query2 掩码中心亮块
    return [logits, boxes, masks]


def _synthetic_layout_b() -> list[np.ndarray]:
    """Layout B：dets xyxy 输入像素 + labels int + scores + masks."""
    q = 4
    dets = np.full((1, q, 4), 10.0, dtype=np.float32)
    dets[0, 0] = [32, 32, 96, 96]
    labels = np.zeros((1, q), dtype=np.int64)
    labels[0, 0] = 0  # 红色方块
    scores = np.full((1, q), 0.01, dtype=np.float32)  # 未选中 query 低分（真实导出行为）
    scores[0, 0] = 0.9
    masks = np.full((1, q, 16, 16), -5.0, dtype=np.float32)
    masks[0, 0, 6:10, 6:10] = 5.0
    return [dets, labels, scores, masks]


def test_decode_layout_a_logits_style() -> None:
    raw = decode_rfdetr_outputs(
        _synthetic_layout_a(), LABELS, SIZE, conf_threshold=0.25, top_k=100
    )
    assert len(raw) == 1  # 其余 query sigmoid(-10)≈0 被阈值过滤
    label, score, xyxy, mask = raw[0]
    assert label == "蓝色方块"
    assert abs(score - 0.982) < 0.01
    # cxcywh(0.5,0.5,0.5,0.5) -> xyxy(32,32,96,96) @ input 128
    assert np.allclose(xyxy, [32, 32, 96, 96], atol=1e-4)
    assert mask is not None and mask.shape == (SIZE, SIZE)
    assert mask[64, 64] and not mask[0, 0]


def test_decode_layout_b_dets_labels_style() -> None:
    raw = decode_rfdetr_outputs(
        _synthetic_layout_b(), LABELS, SIZE, conf_threshold=0.25, top_k=100
    )
    assert len(raw) == 1
    label, score, xyxy, mask = raw[0]
    assert label == "红色方块"
    assert abs(score - 0.9) < 1e-6
    assert np.allclose(xyxy, [32, 32, 96, 96], atol=1e-4)
    assert mask is not None and mask[64, 64]


def test_decode_layout_b_requires_labels() -> None:
    dets = np.zeros((1, 2, 4), dtype=np.float32)
    with pytest.raises(BackendNotReady):
        decode_rfdetr_outputs([dets], LABELS, SIZE, conf_threshold=0.25)


def test_decode_rejects_unknown_layout() -> None:
    with pytest.raises(BackendNotReady):
        decode_rfdetr_outputs(
            [np.zeros((1, 3), dtype=np.float32)], LABELS, SIZE, conf_threshold=0.25
        )


def test_map_to_frame_scales_box_and_mask() -> None:
    label, score, xyxy, mask = decode_rfdetr_outputs(
        _synthetic_layout_a(), LABELS, SIZE, conf_threshold=0.25
    )[0]
    det = _map_to_frame(label, score, xyxy, mask, SIZE, 640, 480)
    # 缩放系数 sx=5, sy=3.75：box (32,32,96,96) -> (160,120,480,360)
    assert np.allclose([det.x1, det.y1, det.x2, det.y2], [160, 120, 480, 360], atol=1.0)
    assert det.mask is not None and det.mask.shape == (480, 640)
    assert det.mask[240, 320]  # 帧中心在掩码内


def test_default_backend_is_rfdetr_seg() -> None:
    config = InferenceConfig()
    assert config.backend == "rfdetr_seg"
    assert config.input_size == 312  # RF-DETR-Seg Nano 官方分辨率
    assert config.background_class_id == -1  # 默认按微调（连续 ID）语义
    assert "mock" != config.backend


def test_decode_official_export_dict_with_background_slot() -> None:
    """官方导出契约测试（num_classes==3 陷阱 + 背景槽）.

    官方导出：{"dets": 归一化 cxcywh, "labels": 未激活 logits (1,Q,C+1)}。
    3 类时 logits 末维=4 与框末维相同——按名称路由才能避免静默交换。
    背景槽（-1）分数设得最高，验证其被正确剔除且类别 ID 不偏移。
    """
    q = 5
    outputs = {
        "dets": np.full((1, q, 4), 0.5, dtype=np.float32),
        "labels": np.full((1, q, 4), -10.0, dtype=np.float32),  # 3 类 + 1 背景槽
        "masks": np.full((1, q, 16, 16), -5.0, dtype=np.float32),
    }
    # query1: 蓝色方块(slot1=4.0)；背景槽(slot3=8.0)分数最高但必须被剔除
    outputs["labels"][0, 1, 1] = 4.0
    outputs["labels"][0, 1, 3] = 8.0
    outputs["dets"][0, 1] = [0.25, 0.25, 0.5, 0.5]  # xyxy @128 = (0,0,64,64)
    outputs["masks"][0, 1, 4:12, 4:12] = 5.0

    raw = decode_rfdetr_outputs(
        outputs, LABELS, SIZE, conf_threshold=0.25,
        top_k=100, background_class_id=-1,
    )
    assert len(raw) == 1  # 背景槽高分被剔除，仅剩 foreground 检测
    label, score, xyxy, mask = raw[0]
    assert label == "蓝色方块"  # slot1 -> labels[1]，类别未因背景槽偏移
    assert abs(score - 0.982) < 0.01
    assert np.allclose(xyxy, [0.0, 0.0, 64.0, 64.0], atol=1e-3)
    assert mask is not None and mask[64, 64]


def test_decode_official_export_background_none_keeps_all_slots() -> None:
    """官方 COCO 预训练权重：background_class_id=None，全部槽位为前景."""
    outputs = {
        "dets": np.zeros((1, 2, 4), dtype=np.float32),
        "labels": np.full((1, 2, 4), -10.0, dtype=np.float32),
    }
    outputs["labels"][0, 0, 3] = 6.0  # 最后一槽=前景类（COCO 稀疏 ID 语义）

    raw = decode_rfdetr_outputs(
        outputs, LABELS, SIZE, conf_threshold=0.25,
        top_k=100, background_class_id=None,
    )
    assert len(raw) == 1
    label, score, _, _ = raw[0]
    assert label is None  # 类别 3 超出 3 类标签表 -> unknown（结构性正确即可）
    assert abs(score - 0.9975) < 0.01


def test_factory_creates_rfdetr_backend() -> None:
    backend = create_backend(InferenceConfig())
    assert isinstance(backend, RFDetrSegBackend)
    # YOLO 路径仍可创建（双模型共存）
    from aibox_roboticdemo.inference.onnx_backend import OnnxRuntimeBackend

    yolo = create_backend(InferenceConfig(backend="onnx", model_path="x.onnx", input_size=640))
    assert isinstance(yolo, OnnxRuntimeBackend)


def test_load_fails_closed_when_model_missing(tmp_path) -> None:
    backend = RFDetrSegBackend(
        model_path=str(tmp_path / "no_such_model.onnx"), labels=LABELS
    )
    with pytest.raises(BackendNotReady):
        backend.load()
