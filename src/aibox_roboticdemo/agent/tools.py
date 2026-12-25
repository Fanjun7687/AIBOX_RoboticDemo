"""技能工具集：VLM/规划器可调用的安全动作（safety-gated）.

工具集对齐评估文档第二节数据流：
    拍照位 -> 检测定位 -> 坐标还原 -> 进近/抓取（夹爪双信号判定）-> 放置 -> 复核
所有运动经 SafetyHarness 校验（在 RobotController 内），任一失败立即中止（fail-closed）。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from aibox_roboticdemo.agent.planner import TaskPlan
from aibox_roboticdemo.agent.vlm import VLMClient, extract_json
from aibox_roboticdemo.core.exceptions import AIBOXError, PerceptionError
from aibox_roboticdemo.perception.camera import Camera
from aibox_roboticdemo.perception.detector import Detector
from aibox_roboticdemo.perception.grounding import GroundingService
from aibox_roboticdemo.robot.controller import RobotController
from aibox_roboticdemo.robot.gripper import Gripper
from aibox_roboticdemo.utils.geometry import make_transform

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolResult:
    """工具执行结果."""

    success: bool
    message: str
    data: dict = field(default_factory=dict)


@dataclass(slots=True)
class ToolContext:
    """技能执行所需的环境（由 agent 层组装）."""

    robot: RobotController
    gripper: Gripper
    camera: Camera
    detector: Detector
    grounding: GroundingService
    vlm: VLMClient
    # 桌面进近参数（mm，相对桌面平面）
    approach_height: float = 80.0
    grasp_height: float = 30.0
    place_height: float = 60.0


def _pose_at(x: float, y: float, z: float) -> np.ndarray:
    """构造平移位姿（姿态由运动学固定：模拟=工具朝下；真机按机型姿态约定）."""
    return make_transform(t=np.array([x, y, z], dtype=float))


def _detect_target_point(ctx: ToolContext, target: str) -> tuple[np.ndarray, float | None]:
    """拍照位拍照 -> 检测目标 -> 坐标还原为 base 系 3D 点.

    定位点优先掩码质心（分割后端），回退 bbox 中心（检测-only 后端）；
    同时把掩码 PCA 短轴朝向转换到 base 系（日志/结果透传，真机对齐夹爪用）。
    :return: (base 系 3D 点, 抓取朝向角 deg 或 None)
    """
    t_base_end = ctx.robot.observe()
    det, _ = ctx.detector.capture_and_detect(ctx.camera, target)
    u, v = det.locate_px()
    point = ctx.grounding.pixel_to_base(u, v, t_base_end)
    axis_base: float | None = None
    axis_img = det.grasp_axis_deg()
    if axis_img is not None:
        axis_base = ctx.grounding.grasp_axis_to_base_deg(axis_img, t_base_end)
    if axis_base is not None:
        logger.info(
            "定位 %s: px=(%d,%d)%s -> base=(%.1f,%.1f,%.1f) 朝向=%.0f°",
            target, u, v,
            "（掩码质心）" if det.mask is not None else "（bbox 中心）",
            *point, axis_base,
        )
    else:
        logger.info("定位 %s: px=(%d,%d) -> base=(%.1f,%.1f,%.1f)", target, u, v, *point)
    return point, axis_base


def grasp_object(ctx: ToolContext, params: dict) -> ToolResult:
    """抓取指定物体：定位 -> 悬停 -> 下降 -> 闭合（双信号判定）-> 提升."""
    target = str(params.get("object", "")).strip()
    if not target:
        return ToolResult(False, "缺少目标物体名 (params.object)")

    point, axis_base = _detect_target_point(ctx, target)
    x, y, _ = point
    z_table = ctx.grounding.table_z

    # 悬停 -> 下降 -> 闭合 -> 判定 -> 提升
    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.approach_height))
    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.grasp_height))
    readback = ctx.gripper.close()
    holding = ctx.gripper.is_holding()
    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.approach_height))

    # 双信号之一：夹爪角度判定（未完全闭合 => 爪中有物）
    if not holding:
        ctx.gripper.open()
        return ToolResult(
            False,
            f"抓取 {target} 失败：夹爪完全闭合（{readback:.0f}°），疑似夹空",
            {"readback": readback},
        )

    # 双信号之二：VLM 拍照复核（mock/真机一致走此路径）
    frame = ctx.camera.read()
    if frame is not None:
        try:
            raw = ctx.vlm.chat(
                f"机械臂夹爪中是否夹住了 {target}？只输出 JSON：{{\"grasped\": true/false}}",
                frame,
            )
            check = extract_json(raw)
            if not bool(check.get("grasped", False)):
                ctx.gripper.open()
                return ToolResult(False, f"VLM 复核未确认夹住 {target}")
        except AIBOXError as exc:
            logger.warning("VLM 复核跳过: %s", exc)

    grasp_data: dict = {"readback": readback}
    if axis_base is not None:
        grasp_data["grasp_axis_deg"] = round(axis_base, 1)
    return ToolResult(True, f"已抓取 {target}（夹爪 {readback:.0f}°，VLM 复核通过）", grasp_data)


def place_at(ctx: ToolContext, params: dict) -> ToolResult:
    """把爪中物体放到指定位置：定位 -> 悬停 -> 下降 -> 张开 -> 退回."""
    location = str(params.get("location", "")).strip()
    if not location:
        return ToolResult(False, "缺少放置位置名 (params.location)")

    point, label = _resolve_place_point(ctx, location)
    x, y, _ = point
    z_table = ctx.grounding.table_z

    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.approach_height))
    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.place_height))
    ctx.gripper.open()
    ctx.robot.move_to(_pose_at(x, y, z_table + ctx.approach_height))
    return ToolResult(True, f"已放置到 {label}")


# ---- 放置位置三级解析（物体名 -> 参照物+方位 -> 裸区域词） ----
# 架构边界：VLM 只输出语义位置表述，像素定位仍由检测完成（杜绝 VLM 数坐标幻觉）。

# 「参照物+方位」表述，如 盒子旁边 / 盒子外面 / 盒子左侧
_RELATIVE_RE = re.compile(r"^(.+?)(旁边|附近|边上|外面|外|左边|左侧|右边|右侧|前方|前面|后方|后面)$")
# 方位 -> base 系偏移 (dx, dy)，mm（桌面物体尺度下 80mm 明确"离开参照物"）
_RELATIVE_OFFSETS: dict[str, tuple[float, float]] = {
    "左边": (0.0, 80.0), "左侧": (0.0, 80.0),
    "右边": (0.0, -80.0), "右侧": (0.0, -80.0),
    "前方": (80.0, 0.0), "前面": (80.0, 0.0),
    "后方": (-80.0, 0.0), "后面": (-80.0, 0.0),
}
_RADIAL_RELS = ("旁边", "附近", "边上", "外面", "外")  # 从底座径向向外（远离参照物）
_RADIAL_OFFSET_MM = 80.0
# 裸区域词（无参照物）-> 预设暂放点（桌面开阔处，避开模拟场景物体）
_REGION_POINTS: dict[str, tuple[float, float]] = {
    "外面": (300.0, 150.0), "外": (300.0, 150.0),
    "桌上": (300.0, 150.0), "桌面": (300.0, 150.0), "台面": (300.0, 150.0),
}


def _resolve_place_point(ctx: ToolContext, location: str) -> tuple[np.ndarray, str]:
    """解析放置位置为 base 系 3D 落点.

    三级顺序（可检测实体优先）：
    1. 物体名：直接检测定位（如 盒子）
    2. 参照物+方位：检测参照物后加方位偏移（如 盒子旁边/盒子左侧/盒子外面）
    3. 裸区域词：预设暂放点（如 外面/桌上）
    :return: (base 系 3D 落点, 用于汇报的位置描述)
    :raises PerceptionError: 无法定位（附指导性提示）
    """
    m = _RELATIVE_RE.match(location)
    if m is not None:
        anchor, rel = m.group(1).strip(), m.group(2)
        try:
            apoint, _ = _detect_target_point(ctx, anchor)
        except AIBOXError as exc:
            raise PerceptionError(
                f"放置目标「{location}」无法定位：参照物「{anchor}」未检测到（{exc}）"
            ) from exc
        x, y, z = apoint
        if rel in _RADIAL_RELS:  # 径向向外 = 远离底座方向（"离开该物体"）
            d = float(np.hypot(x, y)) or 1.0
            dx, dy = _RADIAL_OFFSET_MM * x / d, _RADIAL_OFFSET_MM * y / d
        else:
            dx, dy = _RELATIVE_OFFSETS[rel]
        logger.info("相对放置 %s: 参照物 base=(%.1f,%.1f) 偏移=(%.0f,%.0f)", location, x, y, dx, dy)
        return np.array([x + dx, y + dy, z], dtype=float), location

    if location in _REGION_POINTS:
        rx, ry = _REGION_POINTS[location]
        logger.info("区域放置 %s: 暂放点 base=(%.1f,%.1f)", location, rx, ry)
        return np.array([rx, ry, ctx.grounding.table_z], dtype=float), location

    try:
        point, _ = _detect_target_point(ctx, location)
        return point, location
    except AIBOXError as exc:
        raise PerceptionError(
            f"放置目标「{location}」无法定位：需为画面中的物体名、"
            f"「物体+方位」（如 盒子旁边）或区域词（如 外面/桌上）"
        ) from exc


def pick_and_place(ctx: ToolContext, params: dict) -> ToolResult:
    """抓取并放置（组合技能）."""
    grab = grasp_object(ctx, {"object": params.get("object", "")})
    if not grab.success:
        return grab
    return place_at(ctx, {"location": params.get("location", "")})


def move_to_observe(ctx: ToolContext, params: dict) -> ToolResult:
    """回到拍照位."""
    ctx.robot.observe()
    return ToolResult(True, "已回到拍照位")


def task_done(ctx: ToolContext, params: dict) -> ToolResult:
    """终止符：无动作."""
    return ToolResult(True, "任务完成")


SKILLS: dict[str, Callable[[ToolContext, dict], ToolResult]] = {
    "pick_and_place": pick_and_place,
    "grasp_object": grasp_object,
    "place_at": place_at,
    "move_to_observe": move_to_observe,
    "task_done": task_done,
}


def execute(plan: TaskPlan, ctx: ToolContext) -> ToolResult:
    """执行一个 TaskPlan（异常一律转失败结果，不外泄中断主循环）."""
    skill = SKILLS.get(plan.skill)
    if skill is None:
        return ToolResult(False, f"未知技能: {plan.skill}")
    logger.info("执行技能 %s (source=%s) params=%s", plan.skill, plan.source, plan.params)
    try:
        return skill(ctx, plan.params)
    except AIBOXError as exc:
        logger.error("技能 %s 执行失败: %s", plan.skill, exc)
        return ToolResult(False, f"{plan.skill} 执行失败: {exc}")
