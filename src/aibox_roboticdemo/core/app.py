"""应用装配与生命周期.

build_context: 按配置组装全链路组件（模拟模式零硬件可跑）
Application:   setup -> (单指令 / 交互循环) -> teardown
"""

from __future__ import annotations

import logging

import numpy as np

from aibox_roboticdemo.agent.agent import VLMAgent
from aibox_roboticdemo.agent.harness import SafetyHarness
from aibox_roboticdemo.agent.planner import Planner
from aibox_roboticdemo.agent.tools import ToolContext
from aibox_roboticdemo.agent.vlm import create_vlm
from aibox_roboticdemo.comm.mock_arm import MockArmDevice
from aibox_roboticdemo.comm.protocol import GenericSerialProtocol, MockJsonProtocol
from aibox_roboticdemo.comm.transport import MockTransport, SerialTransport
from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.core.exceptions import CommunicationError
from aibox_roboticdemo.inference import create_backend
from aibox_roboticdemo.perception.camera import Camera
from aibox_roboticdemo.perception.detector import Detector
from aibox_roboticdemo.perception.grounding import GroundingService
from aibox_roboticdemo.robot.controller import RobotController
from aibox_roboticdemo.robot.gripper import Gripper
from aibox_roboticdemo.robot.kinematics import create_kinematics
from aibox_roboticdemo.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def build_context(config: AppConfig) -> ToolContext:
    """按配置组装全链路（相机/检测/坐标还原/机械臂/夹爪/Harness/VLM）."""
    # 感知链
    camera = Camera(config.camera)
    backend = create_backend(config.inference)
    backend.load()
    detector = Detector(backend, conf_threshold=config.inference.conf_threshold)

    # 手眼/桌面：优先加载标定文件；模拟模式或无文件时用配置默认值
    grounding = _load_grounding(config)

    # 机械臂链（协议适配器 + 传输层 + 运动学 + Harness）
    kinematics = create_kinematics(config.kinematics)
    harness = SafetyHarness(config.safety, joint_limits=config.arm.joint_limits)
    protocol, transport = _build_comm(config)
    robot = RobotController(config.arm, protocol, kinematics, harness)
    gripper = Gripper(protocol, config.gripper)

    # VLM
    vlm = create_vlm(config.vlm)

    return ToolContext(
        robot=robot,
        gripper=gripper,
        camera=camera,
        detector=detector,
        grounding=grounding,
        vlm=vlm,
        approach_height=config.arm.approach_height,
        grasp_height=config.arm.grasp_height,
        place_height=config.arm.approach_height,
    )


def _build_comm(config: AppConfig):
    """组装传输层与协议（模拟/真机切换点）."""
    if config.simulate or config.arm.protocol == "mock":
        device = MockArmDevice()
        return MockJsonProtocol(MockTransport(device)), None
    if config.arm.protocol == "generic":
        transport = SerialTransport(config.serial)
        return GenericSerialProtocol(transport), transport
    raise CommunicationError(f"未知机械臂协议: {config.arm.protocol}")


def _load_grounding(config: AppConfig) -> GroundingService:
    """加载手眼标定结果（无文件时用配置默认，模拟模式足够）."""
    from pathlib import Path

    t_end_cam = None
    table_z = config.table_z
    path = Path(config.calibration_file)
    if path.exists():
        from aibox_roboticdemo.perception.calibration import HandEyeCalibration

        calib = HandEyeCalibration.from_json(path.read_text(encoding="utf-8"))
        t_end_cam = calib.t_end_cam_matrix
        table_z = calib.table_z
        logger.info("已加载标定文件 %s (table_z=%.1f)", path, table_z)
    else:
        logger.info("无标定文件 %s，使用配置默认手眼/桌面参数", path)
    return GroundingService.from_config(config.intrinsics, t_end_cam, table_z)


class Application:
    """应用主类：装配 -> 运行（单指令或交互循环）-> 释放."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.ctx: ToolContext | None = None
        self.agent: VLMAgent | None = None
        self._transport = None
        self._asr = None  # 语音指令客户端（懒加载，见 agent/asr.py）

    def setup(self) -> None:
        """初始化各模块并连接机械臂."""
        logger.info("初始化 %s (simulate=%s) ...", self.config.name, self.config.simulate)
        self.ctx = build_context(self.config)
        # mock 世界视觉契约：mock 相机无法渲染抓取物理，真 VLM 复核前由场景桥
        # 把目标物渲染到夹爪上（mock VLM 无图像输入不受影响；真机相机不走此桥）
        if self.config.vlm.backend != "mock" and self.config.camera.backend == "mock":
            from aibox_roboticdemo.agent.vlm import VLMSceneBridge

            self.ctx.vlm = VLMSceneBridge(self.ctx.vlm)
        self.agent = VLMAgent(Planner(self.ctx.vlm), self.ctx)

        # 打开相机与串口
        self.ctx.camera.open()
        if self.config.simulate or self.config.arm.protocol == "mock":
            self.ctx.robot.protocol.transport.open()
        else:
            from aibox_roboticdemo.comm.protocol import GenericSerialProtocol

            self._transport = self.ctx.robot.protocol.transport
            self._transport.open()
        self.ctx.robot.connect()

    def run_command(self, instruction: str) -> "AgentResult":
        """执行单条指令，返回结构化结果."""
        if self.agent is None:
            raise CommunicationError("应用未初始化，请先 setup()")
        return self.agent.run_command(instruction)

    def run(self, command: str | None = None) -> None:
        """运行入口：单指令模式或交互 REPL."""
        self.setup()
        try:
            if command:
                print(self._format(self.run_command(command)))
                return
            print("AIBOX 智能体就绪（输入指令，voice 语音输入，exit 退出）：")
            while True:
                try:
                    text = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not text:
                    continue
                if text.lower() in {"exit", "quit", "q"}:
                    break
                if text.lower() == "estop":
                    self.ctx.robot.estop()
                    continue
                if text.lower() == "voice":
                    self._voice_input()
                    continue
                print(self._format(self.run_command(text)))
        except KeyboardInterrupt:
            logger.info("收到中断信号，正在退出 ...")
        finally:
            self.teardown()

    def _voice_input(self) -> None:
        """语音输入单轮：录音 -> ASR 转写 -> 回显确认 -> 执行现有链路.

        回显确认把 ASR 误识别的代价从「机械臂做错事」降为「按个 r 重说」。
        """
        from aibox_roboticdemo.agent.asr import create_asr
        from aibox_roboticdemo.audio.mic import record_until_silence
        from aibox_roboticdemo.core.exceptions import AsrError

        if self._asr is None:
            self._asr = create_asr(self.config.asr)
        acfg = self.config.asr
        try:
            pcm = record_until_silence(
                sample_rate=acfg.sample_rate,
                max_seconds=acfg.max_seconds,
                rms_threshold=acfg.vad_rms_threshold,
                tail_ms=acfg.vad_tail_ms,
                device=acfg.device,
            )
            text = self._asr.transcribe(pcm, acfg.sample_rate)
        except AsrError as exc:
            print(f"[语音] 失败: {exc}")
            return
        except Exception as exc:  # 外设/服务意外异常：提示但不杀 REPL
            print(f"[语音] 失败（意外错误）: {exc}")
            logger.debug("voice 意外异常", exc_info=True)
            return
        print(f"[语音] 识别: {text}")
        while True:
            try:
                confirm = input("回车执行 / r 重说 / n 取消 > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return
            if confirm == "r":
                self._voice_input()  # 重说（递归一轮）
                return
            if confirm == "n":
                print("[语音] 已取消")
                return
            break
        print(self._format(self.run_command(text)))

    @staticmethod
    def _format(result) -> str:
        tag = "成功" if result.success else "失败"
        return f"[{tag}|{result.skill}/{result.source}] {result.message}"

    def teardown(self) -> None:
        """释放资源."""
        if self.ctx is not None:
            self.ctx.robot.disconnect()
            self.ctx.camera.close()
        if self._transport is not None:
            self._transport.close()
        logger.info("资源已释放，退出完成")


__all__ = ["Application", "build_context"]
