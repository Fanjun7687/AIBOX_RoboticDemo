"""模拟机械臂设备（MockArmDevice）.

与 MockJsonProtocol/MockTransport 配合构成全链路模拟：
行为规则：
- 位置式运动：直接更新关节状态（无运动时间）
- 夹爪闭合：object_present=True 时停在 hold_angle（25°，模拟夹住物体）
             object_present=False 时到达 closed_angle（10°，夹空）
- 回读：返回当前夹爪角度
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)


class MockArmDevice:
    """模拟机械臂：串口协议的"对端"."""

    def __init__(
        self,
        closed_angle: float = 10.0,
        hold_angle: float = 25.0,
        object_present: bool = True,
    ) -> None:
        self.joints: list[float] = [0.0, 0.0, 0.0]
        self.gripper_angle: float = 90.0
        self.closed_angle = closed_angle
        self.hold_angle = hold_angle
        self.object_present = object_present
        self.estopped = False

    def handle_line(self, line: str) -> str:
        """处理一行 JSON 请求，返回一行 JSON 响应."""
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            return json.dumps({"ok": False, "error": "bad json"})
        cmd = req.get("cmd")
        try:
            if cmd == "handshake":
                resp = {"ok": True, "device": "MockArm", "joints": self.joints}
            elif cmd == "move_joints":
                self.joints = [float(a) for a in req["joints"]]
                resp = {"ok": True, "joints": self.joints}
            elif cmd == "gripper_set":
                target = float(req["angle"])
                if target <= self.closed_angle + 1e-6:
                    # 闭合指令：有物停在 hold_angle，无物到达 closed_angle
                    self.gripper_angle = (
                        self.hold_angle if self.object_present else self.closed_angle
                    )
                else:
                    self.gripper_angle = target
                resp = {"ok": True, "angle": self.gripper_angle}
            elif cmd == "gripper_get":
                resp = {"ok": True, "angle": self.gripper_angle}
            elif cmd == "estop":
                self.estopped = True
                resp = {"ok": True}
            else:
                resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
        except (KeyError, TypeError, ValueError) as exc:
            resp = {"ok": False, "error": str(exc)}
        return json.dumps(resp, ensure_ascii=False)
