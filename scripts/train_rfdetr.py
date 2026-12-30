"""RF-DETR-Seg 微调脚本：自采数据微调（4~5 类色块）+ 导出归位.

用法（项目根目录；uv 一次性隔离环境，含训练依赖，不污染项目 venv）：
    uv run python scripts/prepare_dataset.py --dataset datasets/blocks_seg   # 先规范化
    uv run --no-project --with "rfdetr[train,onnx]" python scripts/train_rfdetr.py ^
        --dataset datasets/blocks_seg

流程：
0. 数据集规范化（scripts/prepare_dataset.py：清幽灵类 + 重排规范类别顺序，训练前必跑）
1. 校验数据集（COCO 格式 + 类别 ID 顺序 ↔ PROJECT_LABELS 对齐自检）
2. RFDETRSegNano() 加载 COCO 预训练权重（已缓存在 ~\\.roboflow\\models，免下载）
3. model.train(...) 微调（train() 返回时已自动加载最优权重，官方契约）
4. model.export(...) 导出 ONNX -> 归位 models/rfdetr_seg_nano.onnx（旧文件备份为 .bak）
5. 打印输出布局（微调后 labels 应为 [1,Q,类数+1]；第一轮 4 类 → 5）

显存参考：Nano@312 微调 8GB 显存足够（batch_size=auto）；CPU 训练不现实（仅调试用）。
完整流程与数据集制作规范见 docs/微调指南_RFDETR自训练.md。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
TARGET = MODEL_DIR / "rfdetr_seg_nano.onnx"

# Roboflow 数据集类别名（ASCII——Roboflow 不接受中文类名，2026-12-29 实测）
# 顺序 = 项目规范顺序（prepare_dataset.py 保证），与 settings.py 中文标签按位置一一对应：
#   red_cube=红色方块  blue_cube=蓝色方块  green_cube=绿色方块  wood_cube=原木方块  box=盒子
# 注：第一轮数据集无盒子（4 类）→ PROJECT_LABELS 临时去掉「box」行；
#     settings.py 的 labels 保持 5 类不动（按 ID 位置映射，第 5 槽不被 4 类模型预测）。
#     盒子到位后恢复 5 类（见微调指南 §2.4）
PROJECT_LABELS = ["red_cube", "blue_cube", "green_cube", "wood_cube"]


def check_dataset(dataset_dir: Path) -> None:
    """训练前自检：目录结构 + 类别 ID 顺序（类别错乱是最常见的翻车点）."""
    ann = dataset_dir / "train" / "_annotations.coco.json"
    if not ann.exists():
        print(f"[错误] 未找到 {ann}——需要 Roboflow 导出的 COCO SEGMENTATION 格式\n"
              f"       （目录结构: dataset/{{train,valid[,test]}}/_annotations.coco.json + 图片）")
        sys.exit(1)

    with open(ann, encoding="utf-8-sig") as f:  # utf-8-sig 兼容 Windows 工具写入的 BOM
        data = json.load(f)
    cats = sorted(data["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    ids = [c["id"] for c in cats]

    print(f"[数据集] {dataset_dir}")
    print(f"  train 图片: {len(data['images'])}, 标注: {len(data['annotations'])}")
    print(f"  类别 ID -> 名称: {dict(zip(ids, names))}")

    if ids != list(range(len(ids))):
        print("[警告] 类别 ID 不连续（非 0-based）。Roboflow 导出应为 0..N-1 连续，"
              "否则背景槽规则会错位，请回 Roboflow 重新导出")
    if names != PROJECT_LABELS:
        print(f"[警告] 类别顺序与项目标签表不一致！\n"
              f"       数据集: {names}\n"
              f"       项目:   {PROJECT_LABELS}\n"
              f"       → 训练后必须把 config/settings.py 的 InferenceConfig.labels "
              f"改成与数据集相同的顺序，否则检测类别会错乱")


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR-Seg 自定义类微调 + ONNX 导出")
    parser.add_argument("--dataset", required=True, help="数据集目录（含 train/_annotations.coco.json）")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", default=None,
                        help="默认: CUDA 用 auto（官方推荐），CPU 用 2")
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数（显存不足时调大）")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率（官方默认 1e-4）")
    parser.add_argument("--output", default=str(ROOT / "training" / "rfdetr_seg"),
                        help="训练输出目录（checkpoint/日志）")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    if not dataset_dir.is_absolute():
        dataset_dir = ROOT / dataset_dir
    check_dataset(dataset_dir)

    import torch
    from rfdetr import RFDETRSegNano

    if args.batch_size is None:
        batch_size = "auto" if torch.cuda.is_available() else 2
    else:
        batch_size = int(args.batch_size) if args.batch_size.isdigit() else args.batch_size
    print(f"\n[1/3] 开始微调: epochs={args.epochs} batch_size={batch_size} "
          f"grad_accum={args.grad_accum} lr={args.lr}")
    print(f"      设备: {'CUDA ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU（仅调试，会非常慢）'}")

    model = RFDETRSegNano()
    model.train(
        dataset_dir=str(dataset_dir),
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=args.output,
    )
    # 官方契约：train() 返回前已把 checkpoint_best_total 权重载入模型对象
    # → 直接 export 即为最优权重，无需手动 load checkpoint

    print(f"\n[2/3] 导出 ONNX（微调后 {len(PROJECT_LABELS)} 类 + 1 背景槽，"
          f"labels 末维应为 {len(PROJECT_LABELS) + 1}）...")
    out_dir = MODEL_DIR / "_export"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    try:
        model.export(format="onnx", output_dir=str(out_dir), opset_version=17)
    except TypeError:  # 兼容不接受 opset_version 的版本
        model.export(format="onnx", output_dir=str(out_dir))

    onnx_files = sorted(out_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"[错误] 导出未生成 ONNX，目录内容: {list(out_dir.iterdir())}")
        sys.exit(1)
    if TARGET.exists():  # 保留 COCO 预训练版本以便回退
        backup = TARGET.with_suffix(".onnx.bak")
        shutil.move(TARGET, backup)
        print(f"      旧模型已备份: {backup.name}")
    shutil.move(onnx_files[0], TARGET)
    for meta in out_dir.glob("*.json"):
        shutil.move(meta, MODEL_DIR / f"rfdetr_seg_nano{meta.suffix}")
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[3/3] 完成: {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")
    print_layout(TARGET)


def print_layout(path: Path) -> None:
    """打印模型输入/输出布局，确认微调后的契约（labels 末维=类数+1）."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    print("\n=== ONNX 布局（真机契约）===")
    print("输入:", [(i.name, i.shape) for i in session.get_inputs()])
    print("输出:", [(o.name, o.shape) for o in session.get_outputs()])
    labels_dim = None
    for o in session.get_outputs():
        if "label" in o.name.lower() and len(o.shape) == 3:
            labels_dim = o.shape[-1]
    if labels_dim is not None:
        expect = len(PROJECT_LABELS) + 1
        flag = "✅" if labels_dim == expect else "⚠️"
        print(f"labels 末维 = {labels_dim}（预期 {expect} = {len(PROJECT_LABELS)} 类 + 1 背景槽）{flag}")
    print("\n下一步:")
    print("  1. 核对 config/settings.py 的 labels 顺序与数据集一致（见上方自检输出）")
    print("  2. background_class_id 保持 -1（微调模型最后一槽为背景，已是默认值）")
    print("  3. 验证: uv run python scripts/check_model.py --background -1")
    print("  4. 效果: uv run aibox-demo detect（模拟帧应检出全部自定义类）")


if __name__ == "__main__":
    main()
