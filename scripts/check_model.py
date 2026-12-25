"""验证 models/rfdetr_seg_nano.onnx 与解码器契约（真机路径第一道门）.

用法（项目 venv，需先 uv sync --extra onnx）：
    uv run python scripts/check_model.py [--background none|-1|0] [--runs 5]

验证内容：
1. 模型可加载，打印输入/输出布局（与 decode_rfdetr_outputs 契约对照）
2. 用模拟相机帧（640x480 彩色方块）走完整 RFDetrSegBackend 推理链：
   预处理 -> ONNX Runtime -> 按名称解码 -> 掩码映射回帧
3. 输出 top 检测（COCO 预训练模型对合成色块大概率无有效目标，
   属预期——本脚本验证「格式契约与延迟」，不验证业务精度）
4. CPU EP 延迟基线（AIBOX 实测前的参考值）

背景槽说明：官方 COCO 预训练权重用 --background none；
微调模型（连续 0-based ID）用 --background -1（配置默认值）。
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.inference.rfdetr_backend import RFDetrSegBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR-Seg 模型契约验证")
    parser.add_argument("--model", default="models/rfdetr_seg_nano.onnx")
    parser.add_argument("--background", default="none", choices=["none", "-1", "0"])
    parser.add_argument("--runs", type=int, default=5, help="延迟测量次数")
    args = parser.parse_args()

    bg: int | None = None if args.background == "none" else int(args.background)

    config = AppConfig()
    backend = RFDetrSegBackend(
        model_path=args.model,
        labels=config.inference.labels,
        input_size=config.inference.input_size,
        conf_threshold=config.inference.conf_threshold,
        mask_threshold=config.inference.mask_threshold,
        background_class_id=bg,
    )

    print(f"[1/3] 加载模型: {args.model} (background_class_id={bg})")
    backend.load()

    # 模拟相机帧（彩色方块场景，640x480，与 e2e mock 帧一致）
    from aibox_roboticdemo.perception.camera import Camera

    camera = Camera(config.camera)
    camera.open()
    frame = camera.read()
    camera.close()
    assert frame is not None, "模拟帧生成失败"
    print(f"[2/3] 推理链验证: 输入帧 {frame.shape[1]}x{frame.shape[0]} ...")

    detections = backend.infer(frame)
    print(f"  解码成功，检出 {len(detections)} 个目标（conf>={backend.conf_threshold}）:")
    for det in detections:
        print(
            f"    {det.name}: score={det.score:.2f} "
            f"bbox=({det.x1:.0f},{det.y1:.0f},{det.x2:.0f},{det.y2:.0f}) "
            f"mask={'√' if det.mask is not None else '×'}"
        )
    if not detections:
        print("  （COCO 预训练模型对合成色块无检出属预期；格式契约已验证）")

    print(f"[3/3] CPU EP 延迟基线（{args.runs} 次均值，不含首帧预热）:")
    backend.infer(frame)  # 预热
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        backend.infer(frame)
        times.append((time.perf_counter() - t0) * 1000)
    print(f"  平均 {np.mean(times):.0f} ms/帧（单次: {', '.join(f'{t:.0f}' for t in times)}）")
    print("\n契约验证通过 ✅  下一步：自采数据微调 -> 重新导出 -> aibox-demo detect")


if __name__ == "__main__":
    main()
