"""本地 FunASR 语音识别服务（Fun-ASR-Nano-2512；与 serve_qwen_vl.py 同构）.

用法（详见 docs/ASR接入评估_FunASR语音指令.md）：
    # 一次性搭建（funasr/torch 独立于业务 venv，不污染项目环境）
    uv venv .venv-asr --python 3.12
    uv pip install --python .venv-asr\\Scripts\\python.exe torch torchaudio "funasr>=1.2"
    uv pip install --python .venv-asr\\Scripts\\python.exe "numpy<2.3" modelscope huggingface_hub

    # 启动服务（后台常驻；默认 CPU，--device cuda 切 GPU）
    .venv-asr\\Scripts\\python.exe scripts/serve_fun_asr.py
    .venv-asr\\Scripts\\python.exe scripts/serve_fun_asr.py --device cuda --port 8001

接口：
    GET  /health                 -> {"status","device","model"}
    POST /v1/asr/transcribe      -> {"text"}（body: {"audio_b64": 16bit PCM, "sample_rate": 16000}）

业务侧（项目 venv）按 config.asr（backend="funasr", base_url 指向本服务）调用；
开发验证用 backend="mock"（固定指令，单变量纪律：管道先行，真模型后换）。
"""

from __future__ import annotations

import argparse
import base64
import json
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ARGS = None  # main() 填充
MODEL = None
DEVICE = "cpu"
LOCK = threading.Lock()  # 模型推理串行（funasr 非线程安全）


def load_model(model_id: str, device: str):
    """加载 FunASR 模型（本地路径优先，否则 ModelScope 自动下载）.

    Fun-ASR-Nano-2512 的 config.yaml 声明 model: FunASRNano（SenseVoice 编码器
    + Qwen3-0.6B decoder），funasr>=1.2 已内置该模型类，直接加载即可。
    """
    global MODEL, DEVICE
    from funasr import AutoModel

    t0 = time.time()
    print(f"[加载] {model_id} -> {device} ...", flush=True)
    MODEL = AutoModel(
        model=model_id,
        device=device,
        trust_remote_code=True,
        disable_update=True,
        disable_pbar=True,
        log_level="ERROR",
    )
    DEVICE = device
    print(f"[加载] 完成 ({time.time() - t0:.0f}s)", flush=True)


def transcribe(pcm: bytes, sample_rate: int) -> str:
    """转写 16bit 单声道 PCM 为文本（写临时 wav 后走文件路径，最稳）."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
        with wave.open(tf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
    try:
        result = MODEL.generate(
            input=wav_path, cache={}, batch_size=1, language="中文", itn=True
        )
    finally:
        Path(wav_path).unlink(missing_ok=True)
    texts = result and result[0] and result[0].get("text", "")
    return str(texts).strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 静默默认访问日志
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "device": DEVICE, "model": ARGS.model})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/asr/transcribe":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            pcm = base64.b64decode(body["audio_b64"])
            sample_rate = int(body.get("sample_rate", 16000))
            t0 = time.time()
            with LOCK:  # 模型推理串行
                text = transcribe(pcm, sample_rate)
            print(f"[转写] {time.time() - t0:.1f}s | {text[:60]!r}", flush=True)
            self._json(200, {"text": text})
        except Exception as exc:  # noqa: BLE001 —— 返回 500 给客户端
            print(f"[错误] {type(exc).__name__}: {exc}", flush=True)
            self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})


def main() -> None:
    global ARGS
    parser = argparse.ArgumentParser(description="FunASR 本地语音识别服务")
    parser.add_argument("--model", default="models/fun-asr-nano-2512",
                        help="本地模型路径（默认已下载）或 ModelScope 模型 id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--device", default=None,
                        help="cpu（默认）| cuda。GPU 需 .venv-asr 装 CUDA torch（与 VLM 服务显存共存见文档）")
    ARGS = parser.parse_args()

    import torch  # noqa: PLC0415 —— 打印版本便于排障
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    device = ARGS.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if ARGS.device == "cuda" and not torch.cuda.is_available():
        print("[警告] 指定 --device cuda 但 CUDA 不可用，回退 CPU", flush=True)
        device = "cpu"
    load_model(ARGS.model, device)

    print(f"[就绪] 监听 http://{ARGS.host}:{ARGS.port}/v1", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
