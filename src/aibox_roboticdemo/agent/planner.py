"""任务规划器：三级决策（Reflex -> Habit -> LLM）.

对应评估文档第二节：
- Reflex: 常见固定指令模板直达，不调用 VLM（亚秒级）
- Habit:  参数化指令模板 + 参数提取（秒级）
- LLM:   其余指令交 VLM 结构化规划（10~30s），输出严格 JSON Schema
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from aibox_roboticdemo.agent.vlm import VLMClient, extract_json
from aibox_roboticdemo.core.exceptions import PlannerError

logger = logging.getLogger(__name__)

# 地点后缀清理："放到盒子那里/盒子那/这里" -> "盒子"（模板/LLM 参数统一规范）
_LOCATION_SUFFIX_RE = re.compile(r"(那[里儿]?|这里|这儿)$")


def _clean_location(name: str) -> str:
    return _LOCATION_SUFFIX_RE.sub("", name.strip()).strip()

# 合法技能集（与 agent/tools.py 的 ToolRegistry 对齐）
VALID_SKILLS = ("pick_and_place", "grasp_object", "place_at", "move_to_observe", "task_done")


@dataclass(slots=True)
class TaskPlan:
    """一次任务规划结果."""

    skill: str
    params: dict = field(default_factory=dict)
    source: str = "reflex"  # reflex | habit | llm


# ---- Reflex / Habit 模板 ----
_RE_GRASP = re.compile(r"^(?:抓起|拿起|抓取)(.+?)[。.!！?？\s]*$")
_RE_PLACE = re.compile(
    r"^(?:把|将)(.+?)(?:放到|放进|放入|移动到|移到)(.+?)(?:上面|上|里面|里|中|内)?[。.!！?？\s]*$"
)
_RE_OBSERVE = re.compile(r"^(复位|归零|回拍照位|回到拍照位)[。.!！?？\s]*$")


def _llm_prompt(instruction: str) -> str:
    """构造 VLM 规划提示词（含 JSON Schema 约束，防幻觉）."""
    return (
        "你是机械臂任务规划器。根据用户指令输出一个 JSON 对象，"
        "不要输出任何解释文字。\n"
        "JSON 格式：\n"
        '{"skill": "pick_and_place|grasp_object|place_at|move_to_observe|task_done",\n'
        ' "params": {"object": "<要抓取的物体名称>", "location": "<放置位置名称>"}}\n'
        "技能说明：\n"
        '- pick_and_place：把某物体抓起并放到某位置（"放到/放进/收进/放回/挪到"等'
        "涉及抓取+放置的指令都用它）\n"
        "- grasp_object：仅抓取，不放（location 留空字符串）\n"
        "- place_at：仅放置（机械爪中已持有物体时）\n"
        "- move_to_observe：回拍照位/复位\n"
        "- task_done：无法理解的指令\n"
        "说明：object 为画面中的物体名称。location 优先写画面中的物体名称（如 盒子）；\n"
        "方位/区域表述写成「参照物体+方位」，如「盒子旁边」「盒子外面」「盒子左侧」；\n"
        "无参照物的区域词（如 外面/桌上）原样输出。无法理解时 skill 用 task_done。\n"
        f"用户指令：{instruction}"
    )


class Planner:
    """三级决策规划器."""

    def __init__(self, vlm: VLMClient) -> None:
        self.vlm = vlm

    def plan(self, instruction: str, image_bgr=None) -> TaskPlan:
        """把自然语言指令解析为 TaskPlan."""
        text = instruction.strip()
        if not text:
            raise PlannerError("空指令")

        # 1) Reflex：固定模板直达
        if m := _RE_OBSERVE.match(text):
            return TaskPlan("move_to_observe", {}, "reflex")
        if m := _RE_GRASP.match(text):
            return TaskPlan("grasp_object", {"object": m.group(1).strip()}, "reflex")

        # 2) Habit：参数化模板
        if m := _RE_PLACE.match(text):
            return TaskPlan(
                "pick_and_place",
                {
                    "object": m.group(1).strip(),
                    "location": _clean_location(m.group(2)),
                },
                "habit",
            )

        # 3) LLM：VLM 结构化规划（最多重试一次）
        for attempt in (1, 2):
            prompt = _llm_prompt(text)
            if attempt == 2:
                prompt += "\n再次强调：只输出一个 JSON 对象，不要任何解释。"
            raw = self.vlm.chat(prompt, image_bgr)
            try:
                data = extract_json(raw)
                return self._validate(data, "llm")
            except (PlannerError,) as exc:
                logger.warning("VLM 规划输出无效 (尝试 %d/2): %s", attempt, exc)
        raise PlannerError(f"无法解析指令: {text}")

    def _validate(self, data: dict, source: str) -> TaskPlan:
        skill = str(data.get("skill", "")).strip()
        if skill not in VALID_SKILLS:
            raise PlannerError(f"非法 skill: {skill!r} (合法: {VALID_SKILLS})")
        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise PlannerError(f"params 必须是对象: {params!r}")
        if "location" in params and isinstance(params["location"], str):
            params["location"] = _clean_location(params["location"])
        return TaskPlan(skill, params, source)
