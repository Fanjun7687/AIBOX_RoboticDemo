"""ASR/音频模块单元测试（纯 mock，无麦克风/服务依赖）."""

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from aibox_roboticdemo.agent.asr import AsrError, FunAsr, MockAsr, create_asr
from aibox_roboticdemo.audio.mic import frame_rms, record_until_silence, speech_end_index
from aibox_roboticdemo.config.settings import AsrConfig


# ---------- asr.py ----------

def test_mock_asr_returns_canned() -> None:
    """mock 后端返回固定指令（单变量纪律：管道先行，业务链路不被 ASR 模型耦合）."""
    client = MockAsr()
    assert client.transcribe(b"\x00" * 1600, 16000) == "请帮我把红色方块放回盒子里"


def test_create_asr_factory() -> None:
    assert isinstance(create_asr(AsrConfig(backend="mock")), MockAsr)
    assert isinstance(create_asr(AsrConfig(backend="funasr")), FunAsr)
    with pytest.raises(AsrError, match="未知 ASR 后端"):
        create_asr(AsrConfig(backend="whisper"))


def test_funasr_empty_audio_rejected() -> None:
    with pytest.raises(AsrError, match="音频为空"):
        FunAsr(AsrConfig()).transcribe(b"", 16000)


def test_funasr_client_against_local_stub() -> None:
    """HTTP 客户端契约：POST /v1/asr/transcribe 携带 b64 音频，解析 {"text"}."""
    captured = {}

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            captured["path"] = self.path
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            captured["audio_b64"] = body["audio_b64"]
            captured["sample_rate"] = body["sample_rate"]
            resp = json.dumps({"text": " 把红色方块放回盒子里 "}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = FunAsr(AsrConfig(backend="funasr", base_url=f"http://127.0.0.1:{server.server_port}"))
        text = client.transcribe(b"\x01\x02" * 100, 16000)
    finally:
        server.shutdown()
        server.server_close()

    assert text == "把红色方块放回盒子里"  # 服务端已 strip，客户端不重复处理
    assert captured["path"] == "/v1/asr/transcribe"
    assert captured["sample_rate"] == 16000
    assert base64.b64decode(captured["audio_b64"]) == b"\x01\x02" * 100


def test_funasr_unreachable_service() -> None:
    """服务未启动时给出可操作的错误提示（含启动命令）."""
    client = FunAsr(AsrConfig(base_url="http://127.0.0.1:9"))  # 9 端口必然拒绝
    with pytest.raises(AsrError, match="serve_fun_asr"):
        client.transcribe(b"\x00" * 1600, 16000)


# ---------- audio/mic.py（纯逻辑，合成 PCM）----------

SR = 16000


def _tone_bytes(seconds: float, amplitude: int) -> bytes:
    """合成正弦语音段（amplitude=0 即静音）."""
    t = np.arange(int(SR * seconds)) / SR
    wave_form = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    return wave_form.tobytes()


def test_frame_rms_distinguishes_speech_and_silence() -> None:
    loud = frame_rms(_tone_bytes(0.1, 5000), SR)
    quiet = frame_rms(_tone_bytes(0.1, 5), SR)
    assert loud and quiet
    assert min(loud) > 1000  # 5000 幅度正弦 RMS ≈ 3500
    assert max(quiet) < 10


def test_speech_end_index_silence_tail() -> None:
    """起音 → 说话 → 静音 tail 帧后判停，索引落在静音段内."""
    speech = [2000.0] * 10  # 10 帧说话
    silence = [10.0] * 10  # 10 帧静音
    end = speech_end_index(speech + silence, threshold=300.0, tail_frames=4)
    assert end is not None
    assert 13 <= end <= 13 + 4  # 判停发生在静音段开头附近


def test_speech_end_index_no_start_no_stop() -> None:
    """未起音恒为 None（等待起音）；起音后静音不足 tail 也不判停."""
    assert speech_end_index([10.0] * 50, threshold=300.0, tail_frames=4) is None
    assert speech_end_index([2000.0] * 10 + [10.0] * 3, threshold=300.0, tail_frames=4) is None


def test_record_wraps_device_error(monkeypatch) -> None:
    """麦克风设备层错误 -> AsrError（带设备枚举与排查提示），REPL 不被外设异常击穿."""
    import sounddevice as sd

    def boom(*args, **kwargs):
        raise RuntimeError("Error querying device -1")

    monkeypatch.setattr(sd, "InputStream", boom)
    with pytest.raises(AsrError) as ei:
        record_until_silence(sample_rate=16000)
    msg = str(ei.value)
    assert "麦克风打开失败" in msg
    assert ("输入设备" in msg) or ("麦克风" in msg)
