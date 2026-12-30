"""Roboflow COCO 导出规范化：清幽灵类 + 重排为项目规范类别顺序（训练前必跑一次）.

为什么需要：
- Roboflow 导出会混入 0 标注的「幽灵类」（如项目同名默认类 aibox-cube）——模型会多学
  一个空类，且按 ID 位置映射会把幽灵 ID 错翻成业务标签（推理时冒出假检测）
- 业务层 settings.labels 的顺序是项目规范（红/蓝/绿/原木方块+盒子，中文），数据集类别
  ID 必须重排成相同顺序——名字可不同（ASCII↔中文映射，见微调指南 §2.2），顺序必须一致

用法（解压导出 zip 后、训练前）：
    uv run python scripts/prepare_dataset.py --dataset datasets/blocks_seg

行为（原地覆写，原 json 备份为 .orig）：
- 全 splits 合计 0 标注的类 → 删除（打印警告）
- 有标注但不在规范表内的类 → 报错退出（Roboflow 类名建错/误标，须回平台修复）
- 剩余类按 CANONICAL 顺序重排 ID 为 0..N-1，annotations.category_id 同步重映射
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 项目规范类别顺序（ASCII 数据集名；与 settings.py 中文标签按位置一一对应）：
#   red_cube=红色方块  blue_cube=蓝色方块  green_cube=绿色方块  wood_cube=原木方块  box=盒子
CANONICAL = ["red_cube", "blue_cube", "green_cube", "wood_cube", "box"]
SPLITS = ("train", "valid", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Roboflow COCO 数据集规范化（训练前必跑）")
    parser.add_argument("--dataset", required=True, help="数据集目录（含 train/_annotations.coco.json）")
    args = parser.parse_args()

    ds = Path(args.dataset)
    if not ds.is_absolute():
        ds = ROOT / ds

    # 1. 读取全部 splits，统计每个类别的标注数（跨 splits 合计）
    splits: dict[str, dict] = {}
    usage: Counter[str] = Counter()
    for split in SPLITS:
        ann = ds / split / "_annotations.coco.json"
        if not ann.exists():
            continue
        data = json.loads(ann.read_text(encoding="utf-8-sig"))
        splits[split] = data
        cats = {c["id"]: c["name"] for c in data["categories"]}
        for a in data["annotations"]:
            usage[cats[a["category_id"]]] += 1
    if not splits:
        sys.exit(f"[错误] {ds} 下未找到任何 _annotations.coco.json")

    all_names = {c["name"] for data in splits.values() for c in data["categories"]}
    ghosts = sorted(n for n in all_names if usage[n] == 0)
    unknown = sorted(n for n in usage if n not in CANONICAL)
    if unknown:
        sys.exit(f"[错误] 有标注的类不在规范表内: {unknown}\n"
                 f"       规范表: {CANONICAL}\n"
                 f"       → 回 Roboflow 检查类名拼写/误标后重新导出")

    # 2. 规范顺序重排：只保留「在表中且有标注」的类，按 CANONICAL 顺序赋 0..N-1
    keep = [n for n in CANONICAL if n in all_names and usage[n] > 0]
    name2new = {n: i for i, n in enumerate(keep)}
    print(f"规范化: {len(all_names)} 类 -> {len(keep)} 类（顺序 {keep}）")
    for g in ghosts:
        print(f"  [删除幽灵类] {g}（0 条标注）")

    # 3. 逐 split 重写 categories + annotations.category_id（原文件备份 .orig）
    for split, data in splits.items():
        ann = ds / split / "_annotations.coco.json"
        backup = ann.with_suffix(".json.orig")
        if not backup.exists():
            shutil.copy2(ann, backup)
        old2new: dict[int, int] = {}
        new_cats = []
        for c in sorted(data["categories"], key=lambda c: c["id"]):
            if c["name"] in name2new:
                old2new[c["id"]] = name2new[c["name"]]
                new_cats.append({**c, "id": name2new[c["name"]]})
        data["categories"] = new_cats
        dropped = 0
        for a in data["annotations"]:
            if a["category_id"] in old2new:
                a["category_id"] = old2new[a["category_id"]]
            else:  # 幽灵类标注（不应发生，防御）
                dropped += 1
        if dropped:
            data["annotations"] = [a for a in data["annotations"] if a["category_id"] in name2new]
            print(f"  [{split}] 另丢弃幽灵类标注 {dropped} 条")
        ann.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        n_img, n_ann = len(data["images"]), len(data["annotations"])
        print(f"  [{split}] categories 重排完成（图片 {n_img} / 标注 {n_ann}，备份 {backup.name}）")

    print("\n完成。下一步: uv run --no-project --with \"rfdetr[train,onnx]\" "
          "python scripts/train_rfdetr.py --dataset " + str(ds))


if __name__ == "__main__":
    main()
