"""标定模块：相机内参、Eye-in-Hand 手眼标定（开环 AX=XB）、桌面平面.

流程（对应评估文档 v1.2 开环标定）：
1. 相机内参：棋盘格多图 -> cv2.calibrateCamera
2. 手眼标定：
   - 机械臂走到 N 个差异位姿（位置式指令，开环：用指令关节角 FK 代替回读位姿）
   - 每个位姿拍摄桌面固定的棋盘格/ArUco -> solvePnP 得 T_cam_board
   - cv2.calibrateHandEye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam)
     -> X: T_end_cam（相机相对末端）
3. 桌面平面：T_base_board = T_base_end @ T_end_cam @ T_cam_board 的平移 Z
   即桌面高度 table_z（标定副产物，白嫖）

标定结果保存为 JSON（calibration_file），运行时由 GroundingService 加载。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

import numpy as np

from aibox_roboticdemo.config.settings import IntrinsicsConfig
from aibox_roboticdemo.core.exceptions import CalibrationError
from aibox_roboticdemo.utils.geometry import make_transform

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HandEyeCalibration:
    """手眼标定结果（可 JSON 持久化）."""

    # T_end_cam：相机系 -> 末端系（cv2.calibrateHandEye 的 cam2gripper）
    t_end_cam: list[list[float]]
    # 桌面平面高度（base 系 Z，mm）
    table_z: float
    # 标定板在 base 系下的平均位姿（调试用）
    t_base_board: list[list[float]] = field(default_factory=list)
    # 样本数与方法名
    n_samples: int = 0
    method: str = "TSAI"
    intrinsics: dict | None = None  # 可附带内参结果

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> HandEyeCalibration:
        data = json.loads(text)
        return cls(
            t_end_cam=data["t_end_cam"],
            table_z=float(data["table_z"]),
            t_base_board=data.get("t_base_board", []),
            n_samples=int(data.get("n_samples", 0)),
            method=data.get("method", "TSAI"),
            intrinsics=data.get("intrinsics"),
        )

    @property
    def t_end_cam_matrix(self) -> np.ndarray:
        return np.asarray(self.t_end_cam, dtype=float)


class HandEyeCalibrator:
    """Eye-in-Hand 开环手眼标定器.

    用法：
        calib = HandEyeCalibrator(intrinsics)
        for pose in poses:
            calib.add_sample(t_base_end=fk(指令关节角), image_bgr=拍照)
        result = calib.calibrate()
        result.to_json() -> 保存 calibration.json
    """

    def __init__(
        self,
        intrinsics: IntrinsicsConfig,
        board: tuple[int, int, float] = (9, 6, 20.0),
    ) -> None:
        """
        :param board: 棋盘格 (内角点列数, 内角点行数, 方格边长 mm)
        """
        self.intrinsics = intrinsics
        self.board = board
        self._r_g2b: list[np.ndarray] = []  # gripper(base)2base：末端->基座 旋转
        self._t_g2b: list[np.ndarray] = []
        self._r_t2c: list[np.ndarray] = []  # target2cam：标定板->相机 旋转
        self._t_t2c: list[np.ndarray] = []
        self._t_base_ends: list[np.ndarray] = []

    def add_sample(
        self, t_base_end: np.ndarray, image_bgr: np.ndarray
    ) -> tuple[bool, str]:
        """添加一组标定样本：指令位姿 FK + 该位姿下拍摄的标定板图像.

        :return: (是否成功, 消息)
        """
        import cv2

        rows, cols, square = self.board
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows), flags=cv2.CALIB_CB_ADAPTIVE_THRESH
        )
        if not found:
            return False, "未检测到棋盘格，请调整拍照位姿或光照"
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

        # 标定板 3D 点（Z=0 平面）
        objp = np.zeros((rows * cols, 3), dtype=np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square

        camera_matrix = np.array(
            [
                [self.intrinsics.fx, 0, self.intrinsics.cx],
                [0, self.intrinsics.fy, self.intrinsics.cy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        dist = np.asarray(self.intrinsics.dist_coeffs, dtype=np.float64).reshape(1, -1)
        ok, rvec, tvec = cv2.solvePnP(objp, corners, camera_matrix, dist)
        if not ok:
            return False, "solvePnP 求解标定板位姿失败"

        r_t2c, _ = cv2.Rodrigues(rvec)
        r_g2b = t_base_end[:3, :3]
        self._r_g2b.append(r_g2b)
        self._t_g2b.append(t_base_end[:3, 3].copy())
        self._r_t2c.append(r_t2c)
        self._t_t2c.append(tvec.reshape(3))
        self._t_base_ends.append(t_base_end.copy())
        return True, f"样本 {len(self._r_g2b)} 已添加"

    def calibrate(self, method: str = "TSAI") -> HandEyeCalibration:
        """求解手眼矩阵与桌面平面."""
        import cv2

        if len(self._r_g2b) < 3:
            raise CalibrationError(
                f"标定样本不足（{len(self._r_g2b)} < 3），建议采集 10~20 组差异位姿"
            )
        method_map = {
            "TSAI": cv2.CALIB_HAND_EYE_TSAI,
            "PARK": cv2.CALIB_HAND_EYE_PARK,
            "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
            "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
            "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
        }
        if method not in method_map:
            raise CalibrationError(f"未知手眼标定方法: {method}")

        r_end_cam, t_end_cam = cv2.calibrateHandEye(
            self._r_g2b,
            self._t_g2b,
            self._r_t2c,
            self._t_t2c,
            method=method_map[method],
        )
        t_end_cam = make_transform(np.asarray(r_end_cam), np.asarray(t_end_cam).reshape(3))

        # 桌面平面：标定板固定桌面 -> 其在 base 系下的 Z 应恒定，取均值
        board_zs: list[float] = []
        t_base_board_last = None
        for t_base_end, r_t2c, t_t2c in zip(
            self._t_base_ends, self._r_t2c, self._t_t2c
        ):
            t_cam_board = make_transform(r_t2c, t_t2c)
            t_base_board = t_base_end @ t_end_cam @ t_cam_board
            board_zs.append(float(t_base_board[2, 3]))
            t_base_board_last = t_base_board
        table_z = float(np.mean(board_zs))
        spread = float(np.std(board_zs))
        if spread > 15.0:
            logger.warning("标定板 Z 波动较大 (std=%.1fmm)，建议重采或检查机械臂重复定位", spread)

        logger.info(
            "手眼标定完成: n=%d method=%s table_z=%.1fmm (std=%.1f)",
            len(self._r_g2b), method, table_z, spread,
        )
        return HandEyeCalibration(
            t_end_cam=t_end_cam.tolist(),
            table_z=table_z,
            t_base_board=(t_base_board_last.tolist() if t_base_board_last is not None else []),
            n_samples=len(self._r_g2b),
            method=method,
        )
