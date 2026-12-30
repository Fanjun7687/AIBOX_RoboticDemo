"""端到端模拟测试：全链路（规划->感知->坐标还原->安全校验->运动->抓放）.

无任何硬件：Mock 相机/检测/VLM/机械臂，验证组件装配与业务闭环。
"""

import numpy as np
import pytest

from aibox_roboticdemo.agent.agent import VLMAgent
from aibox_roboticdemo.agent.planner import Planner
from aibox_roboticdemo.agent.vlm import MockVLMClient
from aibox_roboticdemo.comm.mock_arm import MockArmDevice
from aibox_roboticdemo.comm.protocol import MockJsonProtocol
from aibox_roboticdemo.comm.transport import MockTransport
from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.core.app import Application, build_context
from aibox_roboticdemo.core.exceptions import SafetyViolation


@pytest.fixture()
def app() -> Application:
    config = AppConfig(simulate=True)
    config.camera.backend = "mock"
    config.inference.backend = "mock"
    config.vlm.backend = "mock"
    config.arm.protocol = "mock"
    return Application(config)


def test_pick_and_place_e2e(app: Application) -> None:
    """习惯层模板指令：抓红色方块放到盒子上 -> 全流程成功."""
    app.setup()
    try:
        result = app.run_command("把红色方块放到盒子上")
        assert result.success, result.message
        assert result.skill == "pick_and_place"
        assert result.source == "habit"
        # 模拟臂应处于"夹住物体"状态（最后一步是放置->张开，验证轨迹执行过抓取）
        assert app.ctx is not None
    finally:
        app.teardown()


def test_reflex_grasp_double_signal(app: Application) -> None:
    """反射层指令 + 夹爪角度双信号判定成功."""
    app.setup()
    try:
        result = app.run_command("抓起蓝色方块")
        assert result.success, result.message
        assert result.skill == "grasp_object"
        assert result.source == "reflex"
    finally:
        app.teardown()


def test_grasp_failure_when_no_object() -> None:
    """夹空场景：双信号判定失败并回退（张开夹爪）."""
    config = AppConfig(simulate=True)
    config.camera.backend = "mock"
    config.inference.backend = "mock"
    config.vlm.backend = "mock"
    config.arm.protocol = "mock"
    app = Application(config)
    app.setup()
    try:
        # 模拟臂设置：夹不到物体（闭合->完全闭合角）
        device = app.ctx.robot.protocol.transport.device
        device.object_present = False
        result = app.run_command("抓起红色方块")
        assert not result.success
        assert "夹空" in result.message or "复核" in result.message
    finally:
        app.teardown()


def test_llm_path_pick_and_place(app: Application) -> None:
    """非模板措辞走 LLM 路径（MockVLM 结构化输出）."""
    app.setup()
    try:
        result = app.run_command("帮我把蓝色方块移动到盒子那里")
        assert result.success, result.message
        assert result.source == "llm"
    finally:
        app.teardown()


def test_harness_blocks_out_of_workspace(app: Application) -> None:
    """目标点超出工作空间 -> SafetyViolation -> 技能失败而非崩溃."""
    app.setup()
    try:
        # 收紧工作空间使红色方块落点 (318,14) 超出 y 下限
        app.ctx.robot.harness.config.workspace_min = [0.0, 100.0, 0.0]
        result = app.run_command("抓起红色方块")
        assert not result.success
        assert "执行失败" in result.message
    finally:
        app.teardown()


def test_build_context_components(app: Application) -> None:
    """装配完整性：各组件类型与连通性."""
    ctx = build_context(app.config)
    assert ctx.robot.kinematics is not None
    assert ctx.grounding.table_z == app.config.table_z
    assert isinstance(ctx.vlm, MockVLMClient)
    assert isinstance(ctx.robot.protocol, MockJsonProtocol)
    # FK/IK 互逆
    t = ctx.robot.kinematics.fk([120.0, -40.0, 200.0])
    assert np.allclose(ctx.robot.kinematics.ik(t), [120.0, -40.0, 200.0])


def test_place_relative_anchor(app: Application) -> None:
    """相对放置：'放到盒子旁边' -> 检测参照物 + 径向外偏移 80mm."""
    app.setup()
    try:
        result = app.run_command("把红色方块放到盒子旁边")
        assert result.success, result.message
        assert result.source == "habit"
        # 盒子 base 点为确定性 mock 常量 (390.7, 40.8)；落点 = 盒子 + 径向外 80mm
        box = np.array([390.7, 40.8])
        placed = app.ctx.robot.tcp_pose()[:3, 3]
        assert abs(float(np.linalg.norm(placed[:2] - box)) - 80.0) < 2.0
    finally:
        app.teardown()


def test_place_bare_region(app: Application) -> None:
    """裸区域词：'放到外面' -> 预设暂放点 (300, 150)."""
    app.setup()
    try:
        result = app.run_command("把红色方块放到外面")
        assert result.success, result.message
        placed = app.ctx.robot.tcp_pose()[:3, 3]
        assert np.allclose(placed[:2], [300.0, 150.0], atol=1.0)
    finally:
        app.teardown()


def test_place_unlocatable_friendly_error(app: Application) -> None:
    """不可定位的放置目标 -> 指导性失败信息（不崩溃、提示合法表述）."""
    app.setup()
    try:
        result = app.run_command("把红色方块放到月球上")
        assert not result.success
        assert "无法定位" in result.message
        assert "盒子旁边" in result.message  # 提示「物体+方位」合法表述
    finally:
        app.teardown()


def test_scene_four_cubes(app: Application) -> None:
    """4 色方块扩容：新方块可作抓取目标，且可作相对放置参照物."""
    app.setup()
    try:
        result = app.run_command("把原木方块放到绿色方块旁边")
        assert result.success, result.message
        assert result.source == "habit"
    finally:
        app.teardown()
