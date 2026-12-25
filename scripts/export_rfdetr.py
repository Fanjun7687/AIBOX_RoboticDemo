"""RF-DETR-Seg ONNX 导出脚本（开发机一次性运行，不进入项目依赖）.

用法（项目根目录；uv 创建一次性隔离环境，含 torch/rfdetr，不污染项目 venv）：
    uv run --no-project --with "rfdetr[onnx]" python scripts/export_rfdetr.py

流程：
1. RFDETRSegNano() 自动下载官方 COCO 预训练权重（.pth）
2. export() 导出 FP32 ONNX（含分割掩码头，官方分辨率 312x312）
3. 归位到 models/rfdetr_seg_nano.onnx（与 InferenceConfig 默认路径一致）
4. 打印输入/输出布局（校验与 decode_rfdetr_outputs 的契约）

注意：
- 导出的是 COCO 预训练权重（90 类稀疏 ID）：用于验证导出/解码格式、
  测量推理延迟、并作为微调底座；不能直接识别「红色方块」等自定义类
- 用自采数据微调后重新导出，并把 InferenceConfig.background_class_id
  保持 -1（连续 0-based 类别 ID 的微调模型最后一槽为背景）
- 微调命令（Roboflow 工具链，另需数据集）：
    from rfdetr import RFDETRSegNano
    model = RFDETRSegNano()
    model.train(dataset_dir="...", epochs=50, batch_size=4)
    model.export(format="onnx", output_dir="models/_export")
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
TARGET = MODEL_DIR / "rfdetr_seg_nano.onnx"


def main() -> None:
    from rfdetr import RFDETRSegNano

    MODEL_DIR.mkdir(exist_ok=True)
    out_dir = MODEL_DIR / "_export"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    print("[1/3] 下载官方 COCO 预训练权重并实例化 RFDETRSegNano ...")
    model = RFDETRSegNano()

    print("[2/3] 导出 ONNX（FP32，含分割掩码头）...")
    try:
        model.export(format="onnx", output_dir=str(out_dir), opset_version=17)
    except TypeError:
        # 兼容不接受 opset_version 的版本
        model.export(format="onnx", output_dir=str(out_dir))

    onnx_files = sorted(out_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"[错误] 导出未生成 ONNX，目录内容: {list(out_dir.iterdir())}")
        sys.exit(1)
    shutil.move(onnx_files[0], TARGET)
    for meta in out_dir.glob("*.json"):  # 保留导出元数据（类别表/分辨率等）
        shutil.move(meta, MODEL_DIR / f"rfdetr_seg_nano{meta.suffix}")
    shutil.rmtree(out_dir, ignore_errors=True)

    print(f"[3/3] 完成: {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")
    print_layout(TARGET)


def print_layout(path: Path) -> None:
    """打印模型输入/输出布局（与 rfdetr_backend.decode 的契约对照）."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    print("\n=== ONNX 布局（真机契约）===")
    print("输入:", [(i.name, i.shape) for i in session.get_inputs()])
    print("输出:", [(o.name, o.shape) for o in session.get_outputs()])
    print("提醒: 按名称匹配输出——'labels' 是未激活 logits，'dets' 是归一化 cxcywh 框")


if __name__ == "__main__":
    main()
