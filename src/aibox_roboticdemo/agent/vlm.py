"""VLM 客户端抽象（Qwen3-VL，Genio 官方包）.

后端形态（对应评估文档第一节/附录）：
- MockVLM：离线开发/测试（规则化返回 JSON）
- OpenAICompatVLM：OpenAI 兼容 HTTP 服务（vLLM serve 等），stdlib 实现
- CliVLM：封装 Genio 官方 vlm_cmdline_tool（mllm_llava）进程调用
"""

from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from aibox_roboticdemo.config.settings import VLMConfig
from aibox_roboticdemo.core.exceptions import VLMError

logger = logging.getLogger(__name__)

# 从模型输出中提取第一个 JSON 对象（容忍 markdown 代码块/前后缀文本）
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def extract_json(text: str) -> dict:
    """从 VLM 输出文本中提取第一个（可能嵌套的）JSON 对象；失败抛 VLMError.

    实现说明：模型常输出 markdown 包裹/前后缀文本，且 JSON 可嵌套
    （如 {"skill":..., "params": {...}}），故用括号配对扫描而非简单正则。
    """
    try:  # 快速路径：整段就是 JSON
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise VLMError(f"VLM 输出中未找到 JSON: {text[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    data = json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise VLMError(f"VLM 输出 JSON 解析失败: {candidate[:200]!r}") from exc
                if not isinstance(data, dict):
                    raise VLMError(f"VLM 输出不是 JSON 对象: {data!r}")
                return data
    raise VLMError(f"VLM 输出 JSON 未闭合: {text[start:][:200]!r}")


class VLMClient(ABC):
    """VLM 客户端接口：chat(prompt, image) -> 文本."""

    @abstractmethod
    def chat(self, prompt: str, image_bgr: np.ndarray | None = None) -> str:
        """发送提示（可附图像），返回模型输出文本."""


class MockVLMClient(VLMClient):
    """模拟 VLM：按 prompt 关键词返回确定性 JSON，用于无硬件联调与测试."""

    # 中文参数化指令正则（与 planner.Habit 层一致）
    _PLACE_RE = re.compile(r"(?:把|将)(.+?)(?:放到|放进|放入|移动到|移到)(.+?)(?:上面|上|里面|里|中|内)?[。.!！?？\s]*$")

    def chat(self, prompt: str, image_bgr: np.ndarray | None = None) -> str:
        # 抓取复核
        if "grasped" in prompt:
            return '{"grasped": true}'
        # 参数化任务规划
        m = self._PLACE_RE.search(prompt)
        if m:
            obj, loc = m.group(1).strip(), m.group(2).strip()
            return json.dumps(
                {"skill": "pick_and_place", "params": {"object": obj, "location": loc}},
                ensure_ascii=False,
            )
        # 默认：无法理解
        return '{"skill": "unknown", "params": {}}'


class OpenAICompatVLMClient(VLMClient):
    """OpenAI 兼容 HTTP 客户端（vLLM serve 部署 Qwen3-VL 时使用）."""

    def __init__(self, config: VLMConfig) -> None:
        self.config = config

    def chat(self, prompt: str, image_bgr: np.ndarray | None = None) -> str:
        import urllib.request

        content: list[dict] = [{"type": "text", "text": prompt}]
        if image_bgr is not None:
            import cv2

            ok, buf = cv2.imencode(".jpg", image_bgr)
            if not ok:
                raise VLMError("图像编码失败")
            b64 = base64.b64encode(buf.tobytes()).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )

        body = json.dumps(
            {
                "model": self.config.model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 512,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise VLMError(f"VLM 服务调用失败: {exc}") from exc
        return str(data["choices"][0]["message"]["content"])


class CliVLMClient(VLMClient):
    """Genio 官方 vlm_cmdline_tool（mllm_llava）进程封装.

    官方包调用形态（评估文档附录）：
        mllm_llava <config.yaml> --preformatter Qwen3VLNoInput \
            -i prompt.txt -im image.jpeg -m 128
    """

    def __init__(self, config: VLMConfig) -> None:
        self.config = config

    def chat(self, prompt: str, image_bgr: np.ndarray | None = None) -> str:
        import cv2

        if image_bgr is None:
            raise VLMError("CliVLM 需要图像输入（官方 VLM 工具为图像问答形态）")
        with tempfile.TemporaryDirectory() as tmp:
            prompt_path = Path(tmp) / "prompt.txt"
            image_path = Path(tmp) / "image.jpg"
            prompt_path.write_text(prompt, encoding="utf-8")
            if not cv2.imwrite(str(image_path), image_bgr):
                raise VLMError("临时图像写入失败")

            cmd = [
                self.config.cli_cmd,
                self.config.cli_config,
                "--preformatter", "Qwen3VLNoInput",
                "-i", str(prompt_path),
                "-im", str(image_path),
                "-m", "256",
            ]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True,
                    timeout=self.config.timeout, check=True,
                )
            except (subprocess.SubprocessError, OSError) as exc:
                raise VLMError(f"VLM CLI 调用失败: {exc}") from exc
            return proc.stdout


def create_vlm(config: VLMConfig) -> VLMClient:
    """按配置创建 VLM 客户端."""
    if config.backend == "mock":
        return MockVLMClient()
    if config.backend == "openai":
        return OpenAICompatVLMClient(config)
    if config.backend == "cli":
        return CliVLMClient(config)
    raise VLMError(f"未知 VLM 后端: {config.backend}")


# ---- mock 世界视觉契约：抓取复核场景桥（真 VLM + mock 相机时由 Application 自动装配） ----

# 各目标的桌面色块区域（与 MockCamera._mock_frame 一致）+ 颜色（BGR）
_TABLE_RECT = {
    "红色方块": ((int(0.50 * 640), int(0.38 * 480), int(0.60 * 640), int(0.52 * 480)), (40, 40, 220)),
    "蓝色方块": ((int(0.305 * 640), int(0.555 * 480), int(0.395 * 640), int(0.685 * 480)), (220, 80, 40)),
    "绿色方块": ((int(0.255 * 640), int(0.235 * 480), int(0.345 * 640), int(0.365 * 480)), (60, 220, 60)),
    "原木方块": ((int(0.435 * 640), int(0.555 * 480), int(0.525 * 640), int(0.685 * 480)), (90, 150, 200)),
}
_TARGET_RE = re.compile(r"是否夹住了 (.+?)？")


def render_held_scene(frame: np.ndarray, target: str) -> np.ndarray:
    """把目标物从桌面"拿起"渲染到夹爪尖端——补齐 mock 世界的抓取物理一致性.

    mock 相机帧只有桌面色块、无夹爪，真实 VLM 复核"是否夹住"会诚实回答"没有"。
    本函数绘制可辨识的夹爪（臂杆+安装座+两片爪指）夹住目标物，再裁剪放大夹爪区域，
    让真实 VLM 能明确判断"夹住了"。真机相机（v4l2）画面自带夹爪，不走此桥。
    """
    import cv2

    frame = frame.copy()
    h, w = frame.shape[:2]
    rect_color = _TABLE_RECT.get(target)
    if rect_color is not None:  # 桌面上的该物体被拿走：回填背景渐变
        (x0, y0, x1, y1), _ = rect_color
        frame[y0:y1, x0:x1, 0] = np.linspace(40, 120, w, dtype=np.uint8)[x0:x1][None, :]
        frame[y0:y1, x0:x1, 1] = 60
        frame[y0:y1, x0:x1, 2] = 60

    cx = w // 2
    frame[0:26, cx - 40 : cx + 40] = (110, 110, 110)   # 臂杆（从画面顶伸入）
    frame[26:34, cx - 60 : cx + 60] = (80, 80, 80)     # 安装座
    frame[34:104, cx - 60 : cx - 34] = (70, 70, 70)    # 左爪指
    frame[34:104, cx + 34 : cx + 60] = (70, 70, 70)    # 右爪指
    held_color = rect_color[1] if rect_color else (120, 120, 120)
    frame[46:98, cx - 34 : cx + 34] = held_color       # 被夹持的目标物

    # 裁剪夹爪区域并放大 2x（VLM 判断聚焦 + 减少视觉 token）
    crop = frame[0:240, cx - 160 : cx + 160]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)


class VLMSceneBridge(VLMClient):
    """仅拦截抓取复核调用改写场景；规划等其余 prompt 原样透传给真实 VLM.

    场景图例随图说明（mock 世界视觉约定）：两片灰色爪指之间的方块=被夹持物。
    装配条件（Application.setup）：VLM 为真实后端（openai/cli）且相机为 mock——
    mock VLM 无图像输入无需桥，真机相机画面自带夹爪不应改写。
    """

    _SCENE_NOTE = (
        "\n（场景说明：图为模拟相机渲染。画面上方中央为机械臂末端夹爪示意——"
        "从顶部伸入的灰色臂杆末端有两片灰色竖直爪指，爪指之间的彩色方块即当前被夹持的物体。）"
    )

    def __init__(self, inner: VLMClient) -> None:
        self.inner = inner

    def chat(self, prompt: str, image_bgr: np.ndarray | None = None) -> str:
        if image_bgr is not None and "是否夹住了" in prompt:
            m = _TARGET_RE.search(prompt)
            image_bgr = render_held_scene(image_bgr, m.group(1) if m else "未知目标")
            prompt = prompt + self._SCENE_NOTE
        return self.inner.chat(prompt, image_bgr)
