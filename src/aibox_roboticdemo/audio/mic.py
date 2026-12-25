"""音频采集（语音指令入口；AIBOX mic / 开发机麦克风）.

- record_until_silence：录一段「说到停」的音频（能量 VAD 判停，16bit 单声道 PCM）
- 纯逻辑（分帧 RMS / 判停状态机）与硬件解耦，可离线单测
- sounddevice 延迟导入：不装该包不影响其余功能（仅 voice 模式需要）
"""

from __future__ import annotations

import logging

import numpy as np

from aibox_roboticdemo.core.exceptions import AsrError

logger = logging.getLogger(__name__)

FRAME_MS = 30  # VAD 帧长（业界常用 10/20/30ms）


def frame_rms(pcm: bytes | np.ndarray, sample_rate: int, frame_ms: int = FRAME_MS) -> list[float]:
    """把 16bit 单声道 PCM 按 frame_ms 分帧，返回每帧 RMS（能量）.

    纯函数：合成 PCM 即可离线测试，不依赖麦克风。
    """
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return []
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    return [float(np.sqrt(np.mean(frame**2))) for frame in frames]


def speech_end_index(
    rms_values: list[float], threshold: float, tail_frames: int
) -> int | None:
    """能量 VAD 判停状态机（纯函数）.

    返回首个满足「已起音（出现过 >= threshold 的帧）且其后连续 tail_frames 帧静音」
    的帧索引；未起音或仍在说话返回 None。
    """
    started = False
    quiet_run = 0
    for i, rms in enumerate(rms_values):
        if rms >= threshold:
            started = True
            quiet_run = 0
        elif started:
            quiet_run += 1
            if quiet_run >= tail_frames:
                return i
    return None


def _mic_error_hint(exc: Exception) -> str:
    """麦克风/PortAudio 异常 -> 可操作的诊断信息（枚举输入设备 + 排查提示）."""
    lines = [f"麦克风打开失败: {exc}"]
    try:
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        inputs = []
        for idx, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] > 0:
                try:
                    host = hostapis[int(info["hostapi"])]["name"]
                except Exception:
                    host = "?"
                inputs.append(f"  [{idx}] {info['name']} ({host}, {int(info['max_input_channels'])}in)")
        if inputs:
            lines.append("当前可见输入设备：")
            lines.extend(inputs)
            lines.append(
                f"系统默认输入设备索引: {sd.default.device[0]}（-1=未设置默认麦克风）。"
                "可临时指定 asr.device=<索引>；或检查 Windows 设置→隐私和安全性→麦克风"
                "（「麦克风访问」与「允许桌面应用访问麦克风」都需开启）"
            )
        else:
            lines.append(
                "未枚举到任何输入设备——检查 Windows 设置→隐私和安全性→麦克风"
                "（「麦克风访问」与「允许桌面应用访问麦克风」都需开启），或插入/启用麦克风"
            )
    except Exception:
        lines.append("（设备枚举失败，PortAudio 可能未正确安装）")
    return "\n".join(lines)


def record_until_silence(
    sample_rate: int = 16000,
    max_seconds: float = 10.0,
    rms_threshold: float = 300.0,
    tail_ms: float = 800.0,
    wait_seconds: float = 5.0,
    device: int | None = None,
) -> bytes:
    """录一段语音：等待起音 -> 说话 -> 静音判停，返回 16bit 单声道 PCM bytes.

    - wait_seconds：起音等待上限（超时报错——用户没说话/麦克风不对）
    - tail_ms：语音后连续静音判定说完（体验关键，可通过 AsrConfig 调）
    - max_seconds：单轮录音硬上限（防失控）
    - device：输入设备索引（None=系统默认；默认设备异常时按诊断提示指定）
    """
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:  # OSError: PortAudio 库缺失
        raise AsrError(
            f"麦克风依赖不可用（{exc}）；voice 模式需安装：uv add sounddevice"
        ) from exc

    frame_len = int(sample_rate * FRAME_MS / 1000)
    tail_frames = max(1, int(tail_ms / FRAME_MS))
    max_frames = int(max_seconds * 1000 / FRAME_MS)
    wait_frames = int(wait_seconds * 1000 / FRAME_MS)

    pcm_chunks: list[np.ndarray] = []
    started = False
    quiet_run = 0
    total_frames = 0

    logger.info("录音开始（说指令；%.1fs 静音判停，最长 %.0fs）...", tail_ms / 1000, max_seconds)
    try:
        with sd.InputStream(
            samplerate=sample_rate, channels=1, dtype="int16", blocksize=frame_len, device=device
        ) as stream:
            while total_frames < max_frames:
                data, overflowed = stream.read(frame_len)
                if overflowed:
                    logger.warning("麦克风缓冲溢出（机器过载），可能丢帧")
                total_frames += 1
                if not started:
                    # 起音前：只留最近 0.5s 音频，避免截掉起音瞬间
                    pcm_chunks.append(data.copy())
                    pcm_chunks = pcm_chunks[-16:]
                    rms = frame_rms(data, sample_rate)
                    if rms and rms[0] >= rms_threshold:
                        started = True
                        logger.info("检测到说话 ...")
                    elif total_frames > wait_frames:
                        raise AsrError(
                            f"等待 {wait_seconds:.0f}s 未检测到说话（麦克风选择/音量？）"
                        )
                    continue

                pcm_chunks.append(data.copy())
                rms = frame_rms(data, sample_rate)
                if rms and rms[0] < rms_threshold:
                    quiet_run += 1
                    if quiet_run >= tail_frames:
                        logger.info("静音判停（%.0fms）", tail_ms)
                        break
                else:
                    quiet_run = 0
    except AsrError:
        raise
    except KeyboardInterrupt as exc:
        raise AsrError("录音被取消") from exc
    except Exception as exc:  # sounddevice.PortAudioError / OSError 等设备层错误
        raise AsrError(_mic_error_hint(exc)) from exc

    if not started:
        raise AsrError(f"{max_seconds:.0f}s 内未检测到说话")

    pcm = np.concatenate(pcm_chunks).tobytes()
    logger.info("录音结束: %.1fs / %dB", len(pcm) / (2 * sample_rate), len(pcm))
    return pcm
