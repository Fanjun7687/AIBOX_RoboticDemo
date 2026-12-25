"""冒烟测试：包版本与核心对象可正常实例化."""

from aibox_roboticdemo import __version__
from aibox_roboticdemo.agent.harness import SafetyHarness
from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.core.app import Application
from aibox_roboticdemo.core.exceptions import AIBOXError, SafetyViolation


def test_version() -> None:
    assert __version__ == "0.3.0"


def test_build_application() -> None:
    app = Application(AppConfig(simulate=True))
    assert app.config.name == "AIBOX RoboticDemo"
    assert app.config.simulate is True


def test_safety_violation_is_aibox_error() -> None:
    assert issubclass(SafetyViolation, AIBOXError)
    harness = SafetyHarness(AppConfig().safety)
    assert harness is not None
