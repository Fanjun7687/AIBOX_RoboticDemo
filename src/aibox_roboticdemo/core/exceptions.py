"""自定义异常体系."""


class AIBOXError(Exception):
    """项目基础异常，所有自定义异常的基类."""


class RobotControlError(AIBOXError):
    """机器人控制异常."""


class PerceptionError(AIBOXError):
    """感知模块异常."""


class CommunicationError(AIBOXError):
    """通信异常."""


class GroundingError(PerceptionError):
    """坐标还原异常（像素 -> 机械臂基座坐标失败）."""


class CalibrationError(PerceptionError):
    """标定异常（内参/手眼标定失败或数据不足）."""


class SafetyViolation(AIBOXError):
    """安全校验失败（Harness fail-closed，动作必须中止）."""


class IKError(RobotControlError):
    """逆运动学求解失败（目标不可达）."""


class PlannerError(AIBOXError):
    """任务规划异常（指令无法解析为有效任务）."""


class VLMError(AIBOXError):
    """VLM 调用/输出异常."""


class AsrError(AIBOXError):
    """ASR（语音识别）调用/采集异常."""


class BackendNotReady(AIBOXError):
    """推理后端不可用（如 CCS-1 SDK 未获取）."""
