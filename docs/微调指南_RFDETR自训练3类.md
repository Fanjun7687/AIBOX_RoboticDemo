# RF-DETR-Seg 自训练微调指南（红色方块/蓝色方块/盒子）

> 适用版本 v0.3.0+ ｜ 2026-12-24 编写 ｜ 上游文档：[Train](https://rfdetr.roboflow.com/latest/learn/train/) · [Dataset Formats](https://rfdetr.roboflow.com/latest/train/dataset-formats/)
>
> 为什么必须微调：RF-DETR 是**闭词汇**模型——当前 `models/rfdetr_seg_nano.onnx`
> 是 COCO 90 类预训练权重，语义上不认识「红色方块」等自定义类（合成场景实测
> top1 分数仅 0.069）。要业务可用，必须自采数据微调后重新导出。

## 一、总路线（4 步）

```
采集+标注（Roboflow, 多边形）──► 微调（scripts/train_rfdetr.py, GPU）──►
导出+归位（脚本自动, models/rfdetr_seg_nano.onnx）──► 验证（check_model → detect → 真机）
```

训练与导出已封装为一个脚本（uv 一次性隔离环境，不污染项目 venv）：

```powershell
uv run --no-project --with "rfdetr[train,onnx]" python scripts/train_rfdetr.py --dataset datasets/blocks_seg
```

## 二、数据集制作（决定成败的环节）

### 2.1 采集

| 项 | 规范 | 原因 |
|----|------|------|
| 设备/分辨率 | **真机 Eye-in-Hand 相机，640×480**（无真机时先用 USB 相机同分辨率） | 训练域 = 推理域，是最重要的原则 |
| 数量 | 每类 ≥100 张（建议总量 400~800，含 valid 15%） | RF-DETR 微调对小数据友好，500 张量级足够 |
| 位置覆盖 | 工作区网格摆位（如 5×5），方块/盒子随机朝向 | 覆盖抓取工作空间全程 |
| 光照 | 现场同款照明为主 + 2~3 种变化（开灯/关灯/侧光） | 防止光照过拟合 |
| 干扰物 | 故意放相似色干扰（红色贴纸、蓝色包装盒等） | 提升判别力，降低误检 |
| 状态覆盖 | 方块单独/多块/叠放/半遮挡；盒子开盖/空盒/已装方块 | 覆盖 demo 全部工况 |
| **不要** | 缩放/旋转增强代替实拍、用不同相机凑数 | 域差异会让微调收益归零 |

### 2.2 标注（Roboflow 平台）

1. [app.roboflow.com](https://app.roboflow.com) 建项目 → 类型选 **Instance Segmentation**
2. 多边形标注：**紧贴物体轮廓**（掩码质量直接决定掩码质心定位精度，框级标注不行）
3. 类名必须与项目标签表**逐字一致**：`红色方块`、`蓝色方块`、`盒子`（中文可直接用）

### 2.3 导出与放置（⚠ 最常见翻车点：类别 ID 顺序）

- 导出格式选 **COCO SEGMENTATION**（不是 YOLO、不是 COCO Detection）
- 解压放到 `datasets/blocks_seg/`（已 gitignore），目录结构：

```
datasets/blocks_seg/
├── train/  _annotations.coco.json + *.jpg
├── valid/  _annotations.coco.json + *.jpg
└── test/   _annotations.coco.json + *.jpg   （可选）
```

- **训练脚本会自动自检**类别 ID 顺序（`categories[].id → name`）：
  - Roboflow 导出应为 0-based 连续 ID（0=红色方块 … 或按平台分配）
  - 若顺序与 `InferenceConfig.labels`（红色方块, 蓝色方块, 盒子）不一致 →
    训练后把 `config/settings.py` 的 `labels` 改成与数据集**相同顺序**，
    否则模型输出的类别名会张冠李戴（脚本会打印对照并警告）

## 三、微调

```powershell
# GPU（8GB 显存足够，batch_size=auto 官方探测；500 张 × 50 epochs 约 1~2h）
uv run --no-project --with "rfdetr[train,onnx]" python scripts/train_rfdetr.py --dataset datasets/blocks_seg

# 常用参数
#   --epochs 50          早停默认开启，50 是稳妥起点
#   --lr 1e-4            官方默认
#   --grad-accum 2       显存吃紧时增大（等效大 batch）
#   --output training/rfdetr_seg   checkpoint/日志目录（已 gitignore）
```

要点（官方文档确认）：

- `RFDETRSegNano()` 自动加载 COCO 预训练权重（已缓存在 `~\.roboflow\models`，**免下载**，
  断网可训）；微调即"从 COCO 底座出发"，收敛快
- 训练数据格式自动识别（找 `train/_annotations.coco.json`）
- **`model.train()` 返回前已自动加载最优权重**（`checkpoint_best_total.pth`，
  按 mask mAP 选优）→ 脚本随后直接 export，无需手动 load checkpoint
- 训练监控：`tensorboard --logdir training/rfdetr_seg`（看 `val/segm_mAP_50_95`）
- 目标参考：3 类高对比色块场景，mask mAP@50 ≥ 0.90 即可支撑抓取（质心对掩码噪声不敏感）

## 四、导出与配置对齐（脚本自动 + 人工确认两处）

脚本自动完成：导出 FP32 ONNX（opset 17）→ 归位 `models/rfdetr_seg_nano.onnx`
（旧 COCO 版自动备份为 `.onnx.bak`）→ 打印布局并校验 `labels 末维 = 4`（3 类+1 背景槽）。

微调后模型契约变化（对照 §双模型文档 4.1 的 COCO 版）：

| 项 | COCO 预训练（现网） | 微调后（3 类） |
|----|--------------------|----------------|
| `labels` 输出 | `[1,100,91]` | `[1,100,4]`（3 类 + 1 背景） |
| `background_class_id` | `None`（check_model 默认） | **`-1`（配置默认值，勿改）** |
| `input_size` | 312 | 312（不变；若训练时改了分辨率必须同步 config） |
| `labels` 顺序 | 无关（全 unknown） | **必须 = 数据集类别 ID 顺序** |

人工确认两处（都在 `config/settings.py` `InferenceConfig`）：
1. `labels` 顺序与训练自检打印的一致
2. `background_class_id = -1`（微调模型最后一槽为背景，v0.3.0 起默认即此，原理见 §八附录）

## 五、验证（本地 → 真机）

```powershell
# 1. 契约验证（注意 --background -1，COCO 权重才用 none）
uv run python scripts/check_model.py --background -1
#    ✅ 标准：布局打印 labels 末维=4；模拟帧应检出目标且 mask=√

# 2. 检测自检
uv run aibox-demo detect
#    ✅ 标准：红色方块/蓝色方块/盒子各自 score>0.5，掩码质心/朝向合理

# 3. 全链路（模拟机械臂）
uv run aibox-demo run --simulate --command "把红色方块放到盒子上"
#    ✅ 标准：抓取→放置成功，VLM 复检通过

# 4. 回归
uv run pytest -q   # 48 项全过（含 num_classes==3 形状歧义回归）
```

真机部署：把 `models/rfdetr_seg_nano.onnx` 拷到 AIBOX 同路径即可（NPU 实测路线
见双模型文档 §4.2）。

## 六、常见问题

| 症状 | 原因 → 处置 |
|------|------------|
| 检出的类别名错乱 | 数据集类别 ID 顺序 ≠ config labels 顺序 → 改 `InferenceConfig.labels` 顺序对齐 |
| 全部检出为 unknown / 分数极低 | `background_class_id` 用了 `None`（COCO 语义）→ 改回 `-1` |
| `labels` 末维不是 4 | 数据集类别数 ≠ 3 或 ID 不连续 → 按 §2.3 检查后重训 |
| 训练 OOM | `--batch-size 2 --grad-accum 4`；仍不够则用 `RFDETRSegNano(resolution=...)` 降分辨率（**必须同步 config `input_size`**） |
| mask 边缘毛刺导致质心抖动 | 标注多边形太粗/太细 → 重新标注该类；或运行期提高 `mask_threshold`（0.5→0.6） |
| 训练集指标高、实测差 | 域差异（相机/光照不一致）→ 按 §2.1 用真机相机重采 |
| 下载权重/依赖失败 | 走代理（注意 one-device 限制）；预训练权重已缓存则训练本身不需要网络 |

## 七、版本与回退

- 微调版与 COCO 版共存：`rfdetr_seg_nano.onnx`（微调）+ `rfdetr_seg_nano.onnx.bak`（COCO）
- 回退：把 `.bak` 改回原名，`check_model.py` 用 `--background none` 验证
- 结构性改造（换标签/换分辨率）后跑 `uv run pytest -q` 确认 48 项回归全过

## 八、附录：为什么需要背景槽

> 解码器参数 `background_class_id`：微调模型用 `-1`（剔除最后一槽），COCO 预训练权重用
> `None`。为什么两种模型不同？为什么这个槽必须剔除？本节一次讲清。

### 8.1 根源：模型永远输出 100 个候选，不管画面里有几个目标

RF-DETR 与 YOLO 的根本区别：**没有"候选框生成 + NMS 筛选"两个阶段**（一对一定义）。
模型固定吐出 100 个 query（候选），每个 query 给出一个框 + 一组类别分数：

```
一张空桌子的照片 → 依然是 100 个 query
                     ├─ query 17: 框在桌角 → 分数需表达"这是背景"
                     ├─ query 42: 框在桌面 → 分数需表达"这是背景"
                     └─ ... 约 95 个 query 都在看"什么都没有"的地方
```

这 95+ 个"空"query 的分数该表达成什么？必须有一个专门出口吸收它们——这就是**背景槽**。

### 8.2 训练时：背景槽是"空 query"的学习目标

每张训练图只有 1~5 个真实目标，其余 95+ 个 query 的监督信号是：

```
背景槽 logit   → 推向 +∞（sigmoid ≈ 1）："这里没东西"
三个真类槽位   → 推向 -∞（sigmoid ≈ 0）
```

若没有背景槽，模型表达"没东西"的唯一方式是把 3 个真类分数**全部压低**。空 query
样本远多于目标 query（95 vs 5），这些"全压低"的梯度会互相干扰，导致真类分数的
**置信度校准变差**——阈值就得反复权衡。有了背景槽，"没东西"的证据有了明确去处，
真类分数只在真目标上高，`conf_threshold=0.25` 这类阈值才可靠。

### 8.3 推理时：必须剔除背景槽（否则冒出幽灵检测）

看我们回归测试（`tests/test_rfdetr_backend.py`）里的真实数值：

```
微调模型输出 4 槽位：[类0 红方块, 类1 蓝方块, 类2 盒子, 类3 背景]

空场景下某 query 的 logits：[-10, -10, -10, +8.0]
sigmoid →                    ~0     ~0     ~0     0.9997 ← 全场最高分！
```

**若不剔除槽位 3**：top-k 命中这个 0.9997 的"背景"，类别 ID 3 不在标签表
`[红方块, 蓝方块, 盒子]` 里 → 映射成 `unknown` → 空桌子上冒出一堆高分幽灵检测。
所以解码流程是：

```
logits [1,100,4] ──剔除背景槽──► [1,100,3] ──sigmoid + top-k──► 真实检出
                        ▲
        RFDetrSegBackend(background_class_id=-1) 做的事
```

### 8.4 为什么 COCO 预训练权重没有背景槽（配置项的由来）

这是两套训练管线的**约定差异**：

| | COCO 预训练（91 槽） | Roboflow 微调（3+1 槽） |
|---|---|---|
| 槽位语义 | 稀疏类别 ID（1~90），无显式背景槽 | 连续 0-based ID（0~2）+ **末尾追加背景槽** |
| 训练管线 | 官方 COCO 管线 | Roboflow 数据集管线（自动追加背景类） |
| 解码处理 | `background_class_id=None`（全槽位当前景） | `background_class_id=-1`（剔除末槽） |

"需要背景槽"本质是 **Roboflow 微调管线的约定**：数据集用连续 ID 时，训练代码在
末尾自动加一个背景类。官方 COCO 权重走稀疏 ID 方案，没有这个槽。我们的解码器
用配置参数同时兼容两种。

**一句话总结**：背景槽是模型说"这里什么都没有"的专用通道——训练时吸收 95% 空
query 的监督信号，推理时它的高分反而代表"无目标"，所以解码时必须先剔除。

> 顺带说明"3 类陷阱"的由来：微调模型 `labels` 末维 = 3+1 = 4，恰好与 `dets`
> 框坐标末维 4 相同——按输出**形状**猜测张量角色会静默交换框与 logits（官方文档
> 明确警告过）。因此解码器一律按输出**名称**路由（`dets`/`labels`/`masks`），
> 仅无名称的合成数组（单测）才走形状启发。
