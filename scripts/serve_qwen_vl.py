"""本地 Qwen3-VL OpenAI 兼容服务（开发机业务验证用；真机走 Genio 官方包/vLLM）.

用法（详见 docs/VLM接入验证_Qwen3-VL-2B本地.md §二）：
    GPU（推荐，需先一次性搭建 .venv-vlm，见文档 §2.1）：
        .venv-vlm\\Scripts\\python.exe scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000
    CPU（uv 一次性隔离环境，不污染项目 venv）：
        uv run --no-project --with torch --with torchvision --with "transformers>=4.57" --with pillow ^
            python scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000

契约（与 src/.../agent/vlm.py OpenAICompatVLMClient 严格对齐）：
- POST /v1/chat/completions：messages[].content = [{"type":"text",...},
  {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}]
- 响应 choices[0].message.content = 纯文本
- GET /health：就绪探针

实现说明：
- CPU 用 float32（AVX2 下 bf16 反而慢），CUDA 用 bfloat16（3060 12GB 足够）
- 推理串行锁（CPU 无并行收益；并发请求排队）
- 贪心解码（业务 JSON 规划要确定性，不要采样）
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = None
PROCESSOR = None
DEVICE = None
LOCK = threading.Lock()
ARGS = None


def _patch_vision_patch_embed(model) -> None:
    """绕过 Conv3d 的 slow_conv_dilated3d 慢速回退（RTX 3060 + cu130 实测 27.7s/次）.

    patch embed 是 kernel=stride=(2,14,14) 的非重叠卷积，数学上等价于
    reshape + 单次 GEMM；直接替换 forward，规避 ATen 的病态慢速路径。
    """
    vis = getattr(model, "visual", None) or getattr(
        getattr(model, "model", None), "visual", None
    )
    if vis is None or not hasattr(vis, "patch_embed"):
        print("[警告] 未找到 vision patch_embed，跳过补丁", flush=True)
        return
    import torch

    proj = vis.patch_embed.proj
    w = proj.weight.flatten(1).contiguous()   # (embed_dim, C*T*H*W)
    b = proj.bias.contiguous()

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.reshape(-1, w.shape[1]).to(dtype=w.dtype)
        return torch.addmm(b, x, w.t())       # (num_patches, embed_dim)

    vis.patch_embed.forward = forward
    print("[补丁] vision patch_embed: Conv3d -> addmm（绕过 slow_conv_dilated3d）", flush=True)


def load_model(model_dir: str):
    global MODEL, PROCESSOR, DEVICE
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
    print(f"[加载] {model_dir} -> {DEVICE} ({dtype}, torch={torch.__version__}) ...", flush=True)
    if DEVICE == "cpu":
        print("[提示] torch 无 CUDA 支持（PyPI 默认轮子为 +cpu 构建）。", flush=True)
        print("       GPU 加载请设置 UV_TORCH_BACKEND=auto 并重跑（见 docs/VLM接入验证_Qwen3-VL-2B本地.md §二）", flush=True)
    t0 = time.time()
    PROCESSOR = AutoProcessor.from_pretrained(model_dir)
    MODEL = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, dtype=dtype
    ).to(DEVICE)
    MODEL.eval()
    _patch_vision_patch_embed(MODEL)
    print(f"[加载] 完成 ({time.time() - t0:.0f}s)，预热中 ...", flush=True)
    # 文本预热：触发内核编译/缓存，首个真实请求不再支付冷启动
    warm = PROCESSOR.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        add_generation_prompt=True, tokenize=False,
    )
    enc = PROCESSOR(text=[warm], return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        MODEL.generate(**enc, max_new_tokens=1, do_sample=False)
    print(f"[就绪] 监听 http://{ARGS.host}:{ARGS.port}/v1", flush=True)


def decode_message(message: dict) -> tuple[str, list]:
    """OpenAI message -> (文本, PIL 图像列表)，保持 text/image 交错顺序."""
    import io

    from PIL import Image

    content = message.get("content")
    parts: list[dict] = []
    images: list[Image.Image] = []
    if isinstance(content, str):
        parts.append({"type": "text", "text": content})
    else:
        for p in content:
            if p.get("type") == "text":
                parts.append({"type": "text", "text": p.get("text", "")})
            elif p.get("type") == "image_url":
                url = p.get("image_url", {}).get("url", "")
                if not url.startswith("data:"):
                    raise ValueError(f"仅支持 data URL 图像: {url[:60]}")
                raw = base64.b64decode(url.split(",", 1)[1])
                # 客户端发送 JPEG；PIL 原生解码，免 opencv 依赖
                images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                parts.append({"type": "image"})
    return parts, images


def generate(parts: list[dict], images: list) -> str:
    import torch

    messages = [{"role": "user", "content": parts}]
    text = PROCESSOR.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    enc = PROCESSOR(
        text=[text], images=images if images else None, return_tensors="pt"
    ).to(DEVICE)
    with torch.inference_mode():
        out = MODEL.generate(
            **enc, max_new_tokens=ARGS.max_new_tokens, do_sample=False
        )
    return PROCESSOR.decode(
        out[0][enc.input_ids.shape[1]:], skip_special_tokens=True
    ).strip()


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
            self._json(200, {"status": "ok", "device": DEVICE})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            message = body["messages"][-1]
            parts, images = decode_message(message)
            t0 = time.time()
            with LOCK:  # CPU 推理串行
                answer = generate(parts, images)
            print(f"[推理] {time.time() - t0:.1f}s | {answer[:80]!r}", flush=True)
            self._json(200, {
                "id": "local", "object": "chat.completion", "model": body.get("model", ""),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": answer}}],
            })
        except Exception as exc:  # noqa: BLE001 —— 返回 500 给客户端
            print(f"[错误] {type(exc).__name__}: {exc}", flush=True)
            self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})


def main() -> None:
    global ARGS
    parser = argparse.ArgumentParser(description="Qwen3-VL 本地 OpenAI 兼容服务")
    parser.add_argument("--model", default="models/qwen3vl-2b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    ARGS = parser.parse_args()
    load_model(ARGS.model)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
