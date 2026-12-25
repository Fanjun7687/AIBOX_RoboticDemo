"""规划器测试：三级决策（Reflex / Habit / LLM）."""

import pytest

from aibox_roboticdemo.agent.planner import Planner
from aibox_roboticdemo.agent.vlm import MockVLMClient, extract_json
from aibox_roboticdemo.core.exceptions import PlannerError, VLMError


def test_reflex_grasp() -> None:
    planner = Planner(MockVLMClient())
    plan = planner.plan("抓起红色方块")
    assert plan.skill == "grasp_object"
    assert plan.params == {"object": "红色方块"}
    assert plan.source == "reflex"


def test_reflex_observe() -> None:
    plan = Planner(MockVLMClient()).plan("回拍照位")
    assert plan.skill == "move_to_observe"
    assert plan.source == "reflex"


def test_habit_pick_and_place() -> None:
    plan = Planner(MockVLMClient()).plan("把蓝色方块放到盒子上")
    assert plan.skill == "pick_and_place"
    assert plan.params == {"object": "蓝色方块", "location": "盒子"}
    assert plan.source == "habit"


def test_llm_fallback() -> None:
    """habit 模板不匹配的措辞走 LLM（MockVLM 返回结构化 JSON）."""
    planner = Planner(MockVLMClient())
    plan = planner.plan("帮我把红色方块移动到盒子那里")
    assert plan.skill == "pick_and_place"
    assert plan.params["object"] == "红色方块"
    assert plan.params["location"] == "盒子"
    assert plan.source == "llm"


def test_invalid_instruction() -> None:
    with pytest.raises(PlannerError):
        Planner(MockVLMClient()).plan("今天天气怎么样")


def test_empty_instruction() -> None:
    with pytest.raises(PlannerError):
        Planner(MockVLMClient()).plan("  ")


def test_extract_json_tolerates_noise() -> None:
    raw = '好的，结果如下：\n```json\n{"skill": "grasp_object", "params": {"object": "笔"}}\n```'
    data = extract_json(raw)
    assert data["skill"] == "grasp_object"


def test_extract_json_missing_raises() -> None:
    with pytest.raises(VLMError):
        extract_json("没有任何结构化输出")
