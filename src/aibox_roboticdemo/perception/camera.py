"""相机/图像采集（1080p，Eye-in-Hand 装于臂上）.

- MockCamera：生成确定性测试帧（无硬件开发/测试用）
- RealCamera：V4L2/USB 相机（OpenCV VideoCapture，真机使用）
"""

from __future__ import annotations

import logging
from pathlib import Path
from platform import system
from typing import Any

import numpy as np

from aibox_roboticdemo.config.settings import CameraConfig
from aibox_roboticdemo.core.exceptions import PerceptionError

logger = logging.getLogger(__name__)


class Camera:
    """相机抽象：open / read / close。read 返回 BGR ndarray 或 None.

    后端（CameraConfig.backend）：
    - mock：确定性合成帧（无硬件开发/测试）
    - v4l2：FAKRA 接口 GMSL 工业相机——相机端 MAX96717 串行器 → 同轴线 →
      主板解串器（MAX9296 等）→ MIPI CSI-2 → SoC，用户态呈现为标准 V4L2
      设备；OpenCV 以 CAP_V4L2 打开，应用层无需感知串行器
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._opened = False
        self._capture: Any = None

    def open(self) -> None:
        """打开相机."""
        if self.config.backend == "mock":
            logger.info("打开模拟相机: %sx%s@%sfps", self.config.width, self.config.height, self.config.fps)
        elif self.config.backend == "v4l2":
            self._open_v4l2()
        else:
            raise PerceptionError(f"未知相机后端: {self.config.backend}（可选 mock | v4l2）")
        self._opened = True

    def _open_v4l2(self) -> None:
        """打开 GMSL/FAKRA 相机（V4L2 设备）并完成格式/缓冲/预热配置."""
        import cv2

        device = self.config.device_id
        # Windows 开发机无 CAP_V4L2，回退 CAP_ANY（真机 Ubuntu 走 V4L2）
        cap_backend = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)
        logger.info(
            "打开 GMSL 相机(V4L2): device=%s (%sx%s@%sfps)",
            device, self.config.width, self.config.height, self.config.fps,
        )
        self._capture = cv2.VideoCapture(device, cap_backend)
        if not self._capture.isOpened():
            raise PerceptionError(f"GMSL 相机打开失败: device={device}\n{self._v4l2_diagnostics()}")

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        if self.config.fourcc:  # GMSL 工业相机常为 YUV422（"UYVY"）；空=不干预
            self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.fourcc))
        if self.config.num_buffers > 0:  # Eye-in-Hand：只留最新帧，避免臂运动后的陈旧画面
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, self.config.num_buffers)
        self._warmup()

    def _warmup(self) -> None:
        """丢弃前 N 帧：GMSL 链路锁定 + AE/AWB 收敛后画面才可用."""
        n = self.config.warmup_frames
        ok_count = 0
        for _ in range(max(n, 1)):
            ok, _ = self._capture.read()
            if ok:
                ok_count += 1
        if ok_count == 0:
            raise PerceptionError(
                f"GMSL 相机已打开但连续 {max(n, 1)} 帧读取失败（链路可能未锁定）\n"
                f"{self._v4l2_diagnostics()}"
            )
        if ok_count < max(n, 1):
            logger.warning("相机预热部分失败: %s/%s 帧有效", ok_count, n)
        logger.info("相机预热完成（丢弃 %s 帧）", max(n, 1))

    @staticmethod
    def _v4l2_diagnostics() -> str:
        """收集 V4L2 诊断信息（Linux 真机）；Windows 开发机返回简短提示."""
        if system() != "Linux":
            return "提示: V4L2 仅在 Linux（AIBOX 真机）可用；Windows 开发机请用 backend='mock'"
        lines = ["V4L2 诊断:"]
        try:
            devs = sorted(Path("/dev").glob("video*"))
            lines.append(f"  /dev/video*: {[str(d) for d in devs] or '无'}")
            by_path = Path("/dev/v4l/by-path")
            if by_path.exists():
                entries = sorted(str(p) for p in by_path.iterdir())
                lines.append(f"  /dev/v4l/by-path: {entries or '无'}")
        except Exception as exc:  # noqa: BLE001 —— 诊断信息尽力而为
            lines.append(f"  枚举失败: {exc}")
        lines.append("  排查: dmesg | grep -iE 'max96717|max9296|csi'")
        lines.append("        v4l2-ctl --list-devices; v4l2-ctl -d <dev> --list-formats-ext")
        lines.append("  GMSL 链路需解串器驱动先完成 MAX96717 初始化（Genio BSP device-tree overlay）")
        return "\n".join(lines)

    def read(self) -> np.ndarray | None:
        """读取一帧 BGR 图像；未打开返回 None."""
        if not self._opened:
            return None
        if self.config.backend == "mock":
            return self._mock_frame()
        if self._capture is None:
            return None
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        """关闭相机."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._opened = False
        logger.info("相机已关闭")

    def _mock_frame(self) -> np.ndarray:
        """确定性测试帧：渐变背景 + 色块（保证每次一致，便于联调）."""
        h, w = self.config.height, self.config.width
        frame = np.full((h, w, 3), 60, dtype=np.uint8)
        frame[:, :, 0] = np.linspace(40, 120, w, dtype=np.uint8)[None, :]
        # 五个色块位置与 MockBackend.FIXED_DETECTIONS 对应（BGR）
        frame[int(0.38 * h):int(0.52 * h), int(0.50 * w):int(0.60 * w)] = (40, 40, 220)   # 红色方块
        frame[int(0.555 * h):int(0.685 * h), int(0.305 * w):int(0.395 * w)] = (220, 80, 40)  # 蓝色方块
        frame[int(0.235 * h):int(0.365 * h), int(0.255 * w):int(0.345 * w)] = (60, 220, 60)  # 绿色方块
        frame[int(0.555 * h):int(0.685 * h), int(0.435 * w):int(0.525 * w)] = (90, 150, 200)  # 原木方块
        frame[int(0.27 * h):int(0.43 * h), int(0.66 * w):int(0.84 * w)] = (40, 160, 40)  # 盒子
        return frame
