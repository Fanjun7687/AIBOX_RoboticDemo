"""检测封装测试：掩码质心定位、PCA 抓取朝向、无掩码回退."""

import cv2
import numpy as np

from aibox_roboticdemo.inference.base import MockBackend
from aibox_roboticdemo.perception.detector import Detection, Detector


def _detect_on_mock(target: str) -> Detection:
    backend = MockBackend()
    backend.load()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    return Detector(backend).detect_one(frame, target)


def test_mock_detection_carries_mask() -> None:
    det = _detect_on_mock("红色方块")
    assert det.mask is not None
    assert det.mask.shape == (480, 640)
    assert det.mask.dtype == bool
    assert det.mask_area > 0


def test_mask_centroid_equals_bbox_center_for_symmetric_mask() -> None:
    """对称椭圆掩码质心 == bbox 中心（e2e 坐标不变的回归保证）."""
    det = _detect_on_mock("红色方块")
    assert det.locate_px() == det.center_px


def test_locate_falls_back_to_bbox_center_without_mask() -> None:
    det = Detection("红色方块", 0.9, 300, 180, 380, 260, mask=None)
    assert det.locate_px() == (340, 220)
    assert det.mask_centroid_px() is None
    assert det.grasp_axis_deg() is None


def test_grasp_axis_horizontal_bar() -> None:
    """水平长条：长轴沿 u，短轴沿 v -> 夹爪开合方向 90°（归一化 -90）."""
    mask = np.zeros((200, 200), dtype=bool)
    cv2.ellipse(mask, (100, 100), (60, 8), 0, 0, 360, 1, thickness=-1)
    det = Detection("长条", 1.0, 40, 92, 160, 108, mask)
    axis = det.grasp_axis_deg()
    assert axis is not None and abs(abs(axis) - 90.0) < 1.0


def test_grasp_axis_vertical_bar() -> None:
    """竖直长条：短轴沿 u -> 0°."""
    mask = np.zeros((200, 200), dtype=bool)
    cv2.ellipse(mask, (100, 100), (8, 60), 0, 0, 360, 1, thickness=-1)
    det = Detection("长条", 1.0, 92, 40, 108, 160, mask)
    axis = det.grasp_axis_deg()
    assert axis is not None and abs(axis) < 1.0


def test_grasp_axis_slanted_bar() -> None:
    """30° 斜长条：短轴 = 30°+90° = 120° -> 归一化 -60°."""
    mask = np.zeros((240, 240), dtype=bool)
    cv2.ellipse(mask, (120, 120), (70, 8), 30, 0, 360, 1, thickness=-1)
    det = Detection("斜条", 1.0, 50, 60, 190, 180, mask)
    axis = det.grasp_axis_deg()
    assert axis is not None and abs(axis + 60.0) < 2.0


def test_detect_filters_by_confidence() -> None:
    backend = MockBackend(score=0.2)
    backend.load()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detector = Detector(backend, conf_threshold=0.5)
    assert detector.detect(frame) == []
