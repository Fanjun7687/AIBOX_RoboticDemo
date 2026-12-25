"""ASR 客户端抽象（Fun-ASR-Nano-2512，语音指令入口）.

后端形态（与 agent/vlm.py 同构）：
- MockAsr:   离线开发/测试，返回固定指令（管道验证，单变量纪律）
- FunAsr:    本地 FunASR HTTP 服务（scripts/serve_fun_asr.py），stdlib 实现

链路位置：mic 采集（audio/mic.py）→ transcribe(pcm) → 文本 → 回显确认
→ Application.run_command(text) → 现有业务链路（规划器不需要感知指令来源）。
"""

from __future__ import annotations

import base64
import json
import logging
import urllib.error
import urllib.request
from abc import ABC, abstractmethod

from aibox_roboticdemo.config.settings import AsrConfig
from aibox_roboticdemo.core.exceptions import AsrError

logger = logging.getLogger(__name__)


class AsrClient(ABC):
    """ASR 客户端接口：transcribe(pcm, sample_rate) -> 转写文本."""

    @abstractmethod
    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        """转写一段 16bit 单声道 PCM 语音为文本."""

    def close(self) -> None:  # noqa: B027 —— mock 后端无资源，HTTP 后端连接短生命周期
        """释放资源（HTTP 客户端为短连接，默认无操作）."""


class MockAsr(AsrClient):
    """离线桩：返回固定指令（管道验证；检测/相机/机械臂/VLM 均保持现状）."""

    def __init__(self, canned: str = "请帮我把红色方块放回盒子里") -> None:
        self.canned = canned

    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        logger.info("[MockASR] 输入 %dB @%dHz -> 固定指令", len(pcm), sample_rate)
        return self.canned


class FunAsr(AsrClient):
    """FunASR 本地服务客户端（serve_fun_asr.py，stdlib HTTP 短连接）."""

    def __init__(self, config: AsrConfig) -> None:
        self.config = config

    def transcribe(self, pcm: bytes, sample_rate: int) -> str:
        if not pcm:
            raise AsrError("音频为空，无法转写")
        payload = json.dumps(
            {"audio_b64": base64.b64encode(pcm).decode("ascii"), "sample_rate": sample_rate}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/v1/asr/transcribe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AsrError(
                f"FunASR 服务不可达（{self.config.base_url}）：{exc}\n"
                f"提示: 先启动服务 .venv-asr\\Scripts\\python.exe scripts/serve_fun_asr.py"
            ) from exc
        text = str(data.get("text", "")).strip()
        if not text:
            raise AsrError("ASR 转写结果为空（说话音量过低或 VAD 截断？）")
        return text


def create_asr(config: AsrConfig) -> AsrClient:
    """按配置构造 ASR 客户端（模拟/真模型切换点）."""
    if config.backend == "mock":
        return MockAsr()
    if config.backend == "funasr":
        return FunAsr(config)
    raise AsrError(f"未知 ASR 后端: {config.backend}（可选 mock | funasr）")
