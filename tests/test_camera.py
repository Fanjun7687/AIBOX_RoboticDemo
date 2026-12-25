"""Camera 单元测试（纯 mock 后端，无硬件依赖）."""

import numpy as np
import pytest

from aibox_roboticdemo.config.settings import CameraConfig
from aibox_roboticdemo.core.exceptions import PerceptionError
from aibox_roboticdemo.perception.camera import Camera


def test_mock_frame_shape_and_colors() -> None:
    """mock 帧 640x480，红色方块色块位于约定位置（BGR）."""
    cam = Camera(CameraConfig())  # 默认 mock 640x480
    cam.open()
    try:
        frame = cam.read()
        assert frame is not None
        assert frame.shape == (480, 640, 3)
        y, x = int(0.45 * 480), int(0.55 * 640)  # 红色方块中心
        b, g, r = (int(v) for v in frame[y, x])
        assert r > 180 and b < 80 and g < 80
    finally:
        cam.close()


def test_read_before_open_returns_none() -> None:
    assert Camera(CameraConfig()).read() is None


def test_unknown_backend_rejected() -> None:
    """未知后端显式报错（含 GMSL 场景拼错 backend 的防呆）."""
    cam = Camera(CameraConfig(backend="fakra_raw"))
    with pytest.raises(PerceptionError, match="未知相机后端"):
        cam.open()


def test_gmsl_config_defaults() -> None:
    """GMSL/FAKRA 真机字段默认值：低延迟缓冲 + 预热丢帧."""
    c = CameraConfig()
    assert c.backend == "mock"  # 默认模拟，真机才切 v4l2
    assert c.num_buffers == 1  # Eye-in-Hand 只留最新帧
    assert c.warmup_frames >= 1  # 链路锁定 + AE 收敛
    assert c.fourcc == ""  # 默认不干预驱动像素格式
    assert c.device_id == 0
    # 路径型设备 ID 可配置（GMSL 推荐稳定路径）
    c2 = CameraConfig(backend="v4l2", device_id="/dev/v4l/by-path/platform-xxx-video-index-0")
    assert c2.device_id.startswith("/dev/v4l/by-path/")
