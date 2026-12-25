"""真 VLM（Qwen3-VL-2B 本地服务）接入的业务链路验证.

前置（窗口 1，模型服务）：
    uv run --no-project --with torch --with "transformers>=4.57" --with pillow ^
        python scripts/serve_qwen_vl.py --model models/qwen3vl-2b

本驱动（窗口 2，项目 venv）：
    uv run python scripts/verify_vlm_e2e.py

单变量原则：本验证只把 VLM 从 mock 换成真实 Qwen3-VL；
检测器（mock，需微调后才有 3 类真检测）、相机、机械臂保持 mock。
抓取复核场景桥（VLMSceneBridge）已随真 VLM 支持迁移入产品代码
（agent/vlm.py），由 Application.setup() 自动装配。

验证点：
1. VLM 视觉 sanity：真实模型描述 mock 相机帧
2. Habit 路径 + 真实 VLM 抓取复核（"把X放到Y" 模板直达，规划不调 VLM）
3. LLM 路径（"请...放回" 不匹配任何模板）+ 真实 VLM 结构化规划 + 复核
"""

from __future__ import annotations

from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.core.app import Application
from aibox_roboticdemo.utils.logger import setup_logging


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="真 VLM（Qwen3-VL-2B）业务链路验证；检测后端可用 --detector 切换"
    )
    parser.add_argument(
        "--detector", default="mock", choices=["mock", "rfdetr_seg"],
        help="检测后端：mock（默认，MockBackend 固定检出）/ rfdetr_seg（真检测模型，"
             "当前为 COCO 预训练权重，不认识红色方块，会在检测步 fail-closed；微调后可用）",
    )
    args = parser.parse_args()

    setup_logging()
    config = AppConfig()
    config.vlm.backend = "openai"          # 真实 Qwen3-VL（本地服务）
    config.vlm.timeout = 300.0             # CPU 推理较慢，放宽超时
    config.inference.backend = args.detector
    # 相机/机械臂保持默认 mock

    app = Application(config)
    app.setup()
    # 抓取复核场景桥由 Application.setup() 自动装配（真 VLM + mock 相机时）

    try:
        print("\n===== [0] VLM 视觉 sanity（真实 Qwen3-VL 描述 mock 帧） =====")
        frame = app.ctx.camera.read()
        desc = app.ctx.vlm.chat("用一句话描述这张图片的主要内容。", frame)
        print(f"VLM 描述: {desc}")

        print("\n===== [1] Habit 路径 + 真实 VLM 抓取复核 =====")
        print(f"结果: {app._format(app.run_command('把红色方块放到盒子上'))}")

        print("\n===== [2] LLM 路径（真实 VLM 结构化规划）+ 抓取复核 =====")
        print(f"结果: {app._format(app.run_command('请帮我把红色方块放回盒子里'))}")
    finally:
        app.teardown()


if __name__ == "__main__":
    main()
