"""坐标还原（Grounding）测试：像素 -> base 系 3D 点.

已知场景：相机在 base (300,0,350)，绕 X 转 180°（俯视）；
K=(600,600,320,240)；桌面 z=10。
"""

import numpy as np
import pytest

from aibox_roboticdemo.config.settings import IntrinsicsConfig
from aibox_roboticdemo.core.exceptions import GroundingError
from aibox_roboticdemo.perception.grounding import GroundingService, PinholeIntrinsics
from aibox_roboticdemo.utils.geometry import make_transform, rot_x


def make_service(table_z: float = 10.0) -> GroundingService:
    # 模拟默认手眼：相机与末端同向（单位旋转）；末端工具朝下 => 视线向下
    t_end_cam = make_transform()
    return GroundingService(
        intrinsics=PinholeIntrinsics(600.0, 600.0, 320.0, 240.0),
        t_end_cam=t_end_cam,
        table_z=table_z,
    )


def make_observe_pose() -> np.ndarray:
    # 模拟拍照位：末端在 (300,0,350)，工具朝下
    return make_transform(r=rot_x(180.0), t=np.array([300.0, 0.0, 350.0]))


def test_pixel_to_base_center() -> None:
    """图像中心像素应落在相机正下方 (300, 0, 10)."""
    service = make_service()
    point = service.pixel_to_base(320, 240, make_observe_pose())
    assert np.allclose(point, [300.0, 0.0, 10.0], atol=1e-6)


def test_pixel_to_base_offset() -> None:
    """偏移像素按针孔模型线性映射到桌面."""
    service = make_service()
    # u=352,v=216 -> dir_c=(0.0533,-0.04,1) -> dir_b=(0.0533,0.04,-1)
    point = service.pixel_to_base(352, 216, make_observe_pose())
    scale = (10 - 350) / (-1)
    expected = np.array([300 + 0.053333 * scale, 0 + 0.04 * scale, 10.0])
    assert np.allclose(point, expected, atol=1e-3)


def test_pixel_to_base_requires_downward_ray() -> None:
    """相机不朝下时必须报错（拍照位姿态错误的防线）."""
    service = make_service()
    # 末端朝上（无旋转）+ 手眼俯视 -> 合成后视线水平/朝上
    up_pose = make_transform(t=np.array([300.0, 0.0, 350.0]))
    with pytest.raises(GroundingError):
        service.pixel_to_base(320, 240, up_pose)


def test_grasp_axis_image_to_base_flips_y() -> None:
    """图像系朝向 -> 基座系：工具朝下 + 手眼无旋转 => y 翻转，角度取反."""
    service = make_service()
    pose = make_observe_pose()
    assert abs(service.grasp_axis_to_base_deg(0.0, pose) - 0.0) < 1e-6
    assert abs(service.grasp_axis_to_base_deg(30.0, pose) + 30.0) < 1e-6
    assert abs(service.grasp_axis_to_base_deg(-90.0, pose) - 90.0) < 1e-6


def test_from_config_defaults() -> None:
    service = GroundingService.from_config(IntrinsicsConfig(), None, 12.0)
    assert service.table_z == 12.0
    # 默认手眼为单位旋转（相机与末端同向，工具朝下 => 视线向下）
    assert np.allclose(service.t_end_cam[:3, :3], np.eye(3), atol=1e-9)
