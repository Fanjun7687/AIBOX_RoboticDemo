"""真机检测探针：USB 摄像头抓一帧真实画面 -> 微调模型检测 -> 输出标注图.

用途：验证微调模型在真实采集域上的效果（训练域 = 推理域原则的落地检查）；
     第二轮 FAKRA 到货后的域对齐验证同样用它。

用法（项目根目录，需 onnxruntime：uv sync --extra onnx）：
    uv run python scripts/detect_probe.py                 # 默认 device 0
    uv run python scripts/detect_probe.py --device 1      # 指定摄像头

输出：控制台打印检测结果 + logs/detect_probe.jpg 标注图（绿框 + 类别/分数）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.inference.rfdetr_backend import RFDetrSegBackend

# 中文类名在 OpenCV putText 无法渲染，标注图用 ASCII 短名
_TAG = {"红色方块": "red", "蓝色方块": "blue", "绿色方块": "green", "原木方块": "wood", "盒子": "box"}


def main() -> None:
    parser = argparse.ArgumentParser(description="真机检测探针（微调模型域验证）")
    parser.add_argument("--device", type=int, default=0, help="摄像头索引（默认 0）")
    args = parser.parse_args()

    config = AppConfig()
    backend = RFDetrSegBackend(
        model_path="models/rfdetr_seg_nano.onnx",
        labels=config.inference.labels,
        input_size=config.inference.input_size,
        conf_threshold=config.inference.conf_threshold,
        mask_threshold=config.inference.mask_threshold,
        background_class_id=-1,  # 微调模型：剔除末尾背景槽
    )
    backend.load()

    cap = cv2.VideoCapture(args.device, getattr(cv2, "CAP_MSMF", cv2.CAP_ANY))
    if not cap.isOpened():
        raise SystemExit(f"摄像头打开失败: device={args.device}（被占用/未连接？）")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读帧失败")

    dets = backend.infer(frame)
    print(f"检出 {len(dets)} 个目标：")
    for d in dets:
        print(f"  {d.name}: score={d.score:.2f} bbox=({d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f})")
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        tag = _TAG.get(d.name, d.name)
        cv2.putText(frame, f"{tag} {d.score:.2f}", (x1, max(y1 - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    out = Path("logs/detect_probe.jpg")
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"标注图已存: {out.resolve()}")


if __name__ == "__main__":
    main()
