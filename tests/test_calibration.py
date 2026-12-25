"""模拟手眼标定测试：合成样本 -> cv2.calibrateHandEye 复原真值.

构造已知 X_end_cam 与固定桌面标定板，生成 5 组差异位姿样本，
验证开环标定（指令位姿=实际位姿的理想情形）能复原 X 与桌面高度。
"""

import numpy as np

from aibox_roboticdemo.config.settings import IntrinsicsConfig
from aibox_roboticdemo.perception.calibration import HandEyeCalibration, HandEyeCalibrator
from aibox_roboticdemo.utils.geometry import make_transform, rot_x, rot_y, rot_z

# 真值：相机相对末端（俯视 + 前置 40mm）
X_TRUE = make_transform(r=rot_x(180.0), t=np.array([0.0, 0.0, 40.0]))
# 真值：标定板固定在桌面 (200, 50, 10)
BOARD_BASE = make_transform(t=np.array([200.0, 50.0, 10.0]))

# 5 组差异位姿（yaw/pitch 组合 + 平移）
POSES = [
    (0.0, 0.0, [200.0, 0.0, 300.0]),
    (15.0, 0.0, [260.0, 40.0, 280.0]),
    (-12.0, 8.0, [150.0, -60.0, 320.0]),
    (25.0, -10.0, [300.0, 80.0, 260.0]),
    (-20.0, 15.0, [180.0, 90.0, 310.0]),
]


def t_base_end_of(yaw: float, pitch: float, xyz: list[float]) -> np.ndarray:
    return make_transform(r=rot_z(yaw) @ rot_y(pitch), t=np.array(xyz))


def test_hand_eye_recovery() -> None:
    intrinsics = IntrinsicsConfig(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    calibrator = HandEyeCalibrator(intrinsics, board=(9, 6, 20.0))

    for yaw, pitch, xyz in POSES:
        t_base_end = t_base_end_of(yaw, pitch, xyz)
        # 由真值合成该位姿下的标定板位姿（相机系）：
        t_cam_board = np.linalg.inv(t_base_end @ X_TRUE) @ BOARD_BASE
        # 绕过图像流程直接注入 solvePnP 的等价结果（单测不依赖图像）
        calibrator._r_t2c.append(t_cam_board[:3, :3])
        calibrator._t_t2c.append(t_cam_board[:3, 3].copy())
        calibrator._r_g2b.append(t_base_end[:3, :3])
        calibrator._t_g2b.append(t_base_end[:3, 3].copy())
        calibrator._t_base_ends.append(t_base_end)

    result = calibrator.calibrate(method="TSAI")
    x_est = result.t_end_cam_matrix

    # 旋转误差 < 2°，平移误差 < 3mm（TSAI 在 5 样本下的合理精度）
    rot_err = np.degrees(np.arccos(np.clip((np.trace(x_est[:3, :3] @ X_TRUE[:3, :3].T) - 1) / 2, -1, 1)))
    trans_err = np.linalg.norm(x_est[:3, 3] - X_TRUE[:3, 3])
    assert rot_err < 2.0, f"旋转误差过大: {rot_err:.2f}°"
    assert trans_err < 3.0, f"平移误差过大: {trans_err:.2f}mm"
    # 桌面高度复原（标定板 Z=10）
    assert abs(result.table_z - 10.0) < 5.0, f"桌面高度偏差过大: {result.table_z:.1f}"


def test_calibration_json_roundtrip() -> None:
    intrinsics = IntrinsicsConfig()
    calibrator = HandEyeCalibrator(intrinsics)
    # 注入 3 组自洽数据（仅验证 JSON 序列化往返，不关心解算精度）
    for yaw, xyz in [(0.0, [200.0, 0.0, 300.0]), (15.0, [260.0, 40.0, 280.0]), (-12.0, [150.0, -60.0, 320.0])]:
        t_base_end = make_transform(r=rot_z(yaw), t=np.array(xyz))
        t_cam_board = np.linalg.inv(t_base_end @ make_transform(r=rot_x(180.0))) @ make_transform(
            t=np.array([200.0, 50.0, 10.0])
        )
        calibrator._r_g2b.append(t_base_end[:3, :3])
        calibrator._t_g2b.append(t_base_end[:3, 3].copy())
        calibrator._r_t2c.append(t_cam_board[:3, :3])
        calibrator._t_t2c.append(t_cam_board[:3, 3].copy())
        calibrator._t_base_ends.append(t_base_end)
    result = calibrator.calibrate()

    restored = HandEyeCalibration.from_json(result.to_json())
    assert np.allclose(restored.t_end_cam_matrix, result.t_end_cam_matrix, atol=1e-9)
    assert restored.table_z == result.table_z
