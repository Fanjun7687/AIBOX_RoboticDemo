"""SafetyHarness 测试：fail-closed 行为."""

import numpy as np
import pytest

from aibox_roboticdemo.agent.harness import SafetyHarness
from aibox_roboticdemo.config.settings import SafetyConfig
from aibox_roboticdemo.core.exceptions import SafetyViolation
from aibox_roboticdemo.utils.geometry import make_transform


def make_harness(max_step: float = 50.0) -> SafetyHarness:
    return SafetyHarness(
        SafetyConfig(
            workspace_min=[0.0, -200.0, 0.0],
            workspace_max=[400.0, 200.0, 400.0],
            max_step=max_step,
        ),
        joint_limits=[[-170.0, 170.0], [-90.0, 90.0]],
    )


def pose(x: float, y: float, z: float) -> np.ndarray:
    return make_transform(t=np.array([x, y, z]))


def test_pose_inside_workspace_passes() -> None:
    harness = make_harness()
    harness.check_pose(pose(100, 0, 50))


def test_pose_outside_workspace_raises() -> None:
    harness = make_harness()
    with pytest.raises(SafetyViolation):
        harness.check_pose(pose(500, 0, 50))  # x 超上限
    with pytest.raises(SafetyViolation):
        harness.check_pose(pose(100, 0, -10))  # z 低于桌面


def test_joint_limits() -> None:
    harness = make_harness()
    harness.check_joints([10.0, -20.0])
    with pytest.raises(SafetyViolation):
        harness.check_joints([200.0, 0.0])  # 关节 0 超限
    with pytest.raises(SafetyViolation):
        harness.check_joints([0.0, 0.0, 0.0])  # 轴数不匹配


def test_step_limit() -> None:
    harness = make_harness(max_step=50.0)
    harness.check_step(pose(0, 0, 0), pose(40, 0, 0))  # 40mm OK
    with pytest.raises(SafetyViolation):
        harness.check_step(pose(0, 0, 0), pose(100, 0, 0))  # 100mm 超限


def test_approve_path_fail_closed() -> None:
    harness = make_harness(max_step=50.0)
    ok_path = [pose(0, 0, 100), pose(40, 0, 100), pose(80, 0, 100)]
    assert harness.approve_path(ok_path) == ok_path
    bad_path = [pose(0, 0, 100), pose(200, 0, 100)]  # 第二步 200mm 超限
    with pytest.raises(SafetyViolation):
        harness.approve_path(bad_path)
