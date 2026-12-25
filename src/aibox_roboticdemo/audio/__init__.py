"""音频采集（麦克风；语音指令入口，见 agent/asr.py 与 docs/ASR接入评估_FunASR语音指令.md）."""

from aibox_roboticdemo.audio.mic import frame_rms, record_until_silence, speech_end_index

__all__ = ["frame_rms", "record_until_silence", "speech_end_index"]
