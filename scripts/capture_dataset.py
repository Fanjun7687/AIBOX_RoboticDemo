"""微调数据采集：USB 摄像头 640×480 采帧（过渡域；训练域=推理域原则见微调指南 §2.1）.

用法（项目根目录）：
    uv run python scripts/capture_dataset.py                     # 默认 device 0
    uv run python scripts/capture_dataset.py --device 1 --dir dataset/images

预览窗口操作：
    空格 = 采一帧（存 --dir，文件名含时间戳）
    q / ESC = 退出

采集建议（微调指南 §2.1）：
    - 俯拍、镜头距桌面 ≈350mm（复刻 Eye-in-Hand 拍照位几何）
    - 固定光照；关闭自动曝光/白平衡（罗技驱动面板）避免颜色漂移
    - 目标 ~500 张：物体位置/旋转/遮挡/多物体同框的组合变化
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="微调数据采集（640×480 采帧）")
    parser.add_argument("--device", type=int, default=0, help="摄像头索引（默认 0）")
    parser.add_argument("--width", type=int, default=640, help="帧宽（默认 640，训练域）")
    parser.add_argument("--height", type=int, default=480, help="帧高（默认 480，训练域）")
    parser.add_argument("--dir", default="datasets/images", help="保存目录（datasets/ 已 gitignore）")
    args = parser.parse_args()

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)

    backend = getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)  # Windows MSMF；其他平台回退默认
    cap = cv2.VideoCapture(args.device, backend)
    if not cap.isOpened():
        raise SystemExit(f"摄像头打开失败: device={args.device}（被占用/未连接？）")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    got_w, got_h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if (got_w, got_h) != (args.width, args.height):
        print(f"[警告] 协商分辨率 {got_w:.0f}x{got_h:.0f} != 请求 {args.width}x{args.height}"
              "（训练域需 640×480，请检查驱动支持的 4:3 模式）")

    count = 0
    print(f"[就绪] 空格=采帧，q/ESC=退出；保存目录 {out.resolve()}")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[错误] 读帧失败（摄像头被占用/断开？），退出")
            break
        disp = frame.copy()
        cv2.putText(disp, f"captured:{count}  [SPACE]=save  [q]=quit",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("capture 640x480 (SPACE=save, q=quit)", disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            name = out / f"img_{time.strftime('%Y%m%d_%H%M%S')}_{count:04d}.jpg"
            cv2.imwrite(str(name), frame)
            count += 1
            print(f"[已存] {name.name}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"[完成] 共采 {count} 张 -> {out.resolve()}")


if __name__ == "__main__":
    main()
