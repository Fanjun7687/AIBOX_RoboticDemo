"""VLMAgent：VLM + Harness 智能体主循环.

数据流（评估文档第二节）：
    用户意图 -> Planner(Reflex/Habit/LLM) -> TaskPlan -> ToolRegistry(safety-gated)
             -> 感知/控制执行 -> ToolResult -> 汇报
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from aibox_roboticdemo.agent.planner import Planner
from aibox_roboticdemo.agent.tools import ToolContext, ToolResult, execute
from aibox_roboticdemo.core.exceptions import AIBOXError, PlannerError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentResult:
    """一次指令执行的最终结果."""

    success: bool
    message: str
    skill: str = ""
    source: str = ""


class VLMAgent:
    """智能体：指令 -> 规划 -> 技能执行 -> 结果."""

    def __init__(self, planner: Planner, ctx: ToolContext) -> None:
        self.planner = planner
        self.ctx = ctx

    def run_command(self, instruction: str, image_bgr=None) -> AgentResult:
        """执行一条自然语言指令."""
        logger.info("收到指令: %s", instruction)
        try:
            plan = self.planner.plan(instruction, image_bgr)
        except PlannerError as exc:
            logger.warning("规划失败: %s", exc)
            return AgentResult(False, f"无法理解指令: {exc}")

        logger.info(
            "规划: skill=%s source=%s params=%s", plan.skill, plan.source, plan.params
        )
        result: ToolResult = execute(plan, self.ctx)
        return AgentResult(
            success=result.success,
            message=result.message,
            skill=plan.skill,
            source=plan.source,
        )
