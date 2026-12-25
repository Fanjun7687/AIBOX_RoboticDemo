"""ASR 语音指令链路验证（模拟模式）：语音 -> ASR 文本 -> 真实 VLM 规划 -> 业务执行.

与 verify_vlm_e2e.py 并列的业务验证驱动（单变量纪律：只把指令输入换成语音，
检测/相机/机械臂保持 mock；VLM 规划与复核为真实 Qwen3-VL）。

前置：
    1. VLM 服务（GPU）：.venv-vlm\\Scripts\\python.exe scripts/serve_qwen_vl.py --port 8000
    2. ASR 后端默认 mock（固定指令，管道验证；FunASR 真模型见
       docs/ASR接入评估_FunASR语音指令.md §七——--asr funasr 需先启动 serve_fun_asr.py）

用法：
    uv run python scripts/verify_asr_e2e.py                # mock ASR 全链路
    uv run python scripts/verify_asr_e2e.py --asr funasr   # 真 FunASR 服务转写

真实麦克风（REPL voice 命令）的录音链路需人工参与，见文档 §四。
"""

from __future__ import annotations

import argparse
import sys
import wave

import numpy as np

from aibox_roboticdemo.agent.asr import create_asr  # noqa: E402
from aibox_roboticdemo.config.settings import AppConfig  # noqa: E402
from aibox_roboticdemo.core.app import Application  # noqa: E402
from aibox_roboticdemo.utils.logger import setup_logging  # noqa: E402

# 合成 1s "语音" PCM（16bit 单声道正弦）：mock ASR 不关心内容
SAMPLE_RATE = 16000


def synth_speech_pcm() -> bytes:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    return (3000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16).tobytes()


def load_wav_pcm(path: str) -> tuple[bytes, int]:
    """读取 16bit PCM WAV（测试语音：Windows TTS Huihui 生成，见 tests/fixtures/）."""
    with wave.open(path, "rb") as wf:
        assert wf.getsampwidth() == 2 and wf.getnchannels() == 1, "仅支持 16bit 单声道 WAV"
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    return pcm, rate


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR 语音指令链路验证（模拟模式）")
    parser.add_argument("--asr", default="mock", choices=["mock", "funasr"],
                        help="ASR 后端：mock（默认，固定指令）/ funasr（本地 FunASR 服务，"
                             "需先启动 scripts/serve_fun_asr.py）")
    parser.add_argument("--audio", default=None,
                        help="指定 16bit 单声道 WAV 作为输入语音（如 tests/fixtures/"
                             "asr_command_zh.wav）；缺省用合成正弦（仅验证管道）")
    args = parser.parse_args()

    setup_logging()
    config = AppConfig()
    config.simulate = True
    config.vlm.backend = "openai"           # 真实 Qwen3-VL（本地服务）
    config.vlm.timeout = 300.0
    config.inference.backend = "mock"       # 单变量：检测保持 mock（COCO 权重不认识色块）
    config.asr.backend = args.asr
    config.asr.timeout = 60.0
    # 相机/机械臂保持默认 mock

    app = Application(config)
    app.setup()
    asr_client = create_asr(config.asr)
    # 抓取复核场景桥由 Application.setup() 自动装配（真 VLM + mock 相机时）

    try:
        print("\n===== [0] 输入语音 =====")
        if args.audio:
            pcm, rate = load_wav_pcm(args.audio)
            print(f"WAV 文件: {args.audio}（{len(pcm)}B @ {rate}Hz）")
        else:
            pcm, rate = synth_speech_pcm(), SAMPLE_RATE
            print(f"合成正弦 PCM: {len(pcm)}B @ {rate}Hz（仅验证管道，无语义）")

        print(f"\n===== [1] ASR 转写（backend={args.asr}） =====")
        text = asr_client.transcribe(pcm, rate)
        expect = "请帮我把红色方块放回盒子里"
        if args.asr == "mock":
            assert text == expect, f"mock ASR 应返回固定指令 {expect!r}，实际 {text!r}"
        print(f"识别文本: {text!r}")

        print("\n===== [2] 业务链路执行（与打字输入同路 run_command） =====")
        result = app.run_command(text)
        print(f"结果: {Application._format(result)}")

        ok = result.success and result.skill == "pick_and_place" and result.source == "llm"
        print(f"\n[{'成功' if ok else '失败'}] ASR 语音指令链路（mock 检测 + 真实 VLM 规划/复核）")
        sys.exit(0 if ok else 1)
    finally:
        app.teardown()


if __name__ == "__main__":
    main()
