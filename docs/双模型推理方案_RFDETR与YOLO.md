# 双模型推理方案：RF-DETR-Seg 与 YOLO —— 评估与落地（v0.3.0）

> 日期：2026-12-24 ｜ 前置文档：`可行性评估_VLM智能体.md`（v1.3）、`代码落地记录.md`
> 状态：**已落地**——RF-DETR-Seg 为默认推理后端，YOLO 保留随时切回；46 测试通过

## 一、结论

| 问题 | 答案 |
|------|------|
| 精度值不值得引入 RF-DETR-Seg？ | 值——掩码质心定位 + PCA 短轴朝向直接提升抓取成功率，正中本项目瓶颈（单目定位精度） |
| 最大的风险？ | MDLA（Genio NPU）算子兼容无官方先例，可能 CPU 回退或需图切分——**AIBOX 实测前不可断言** |
| 改动成本？ | 小：新增 1 个后端 + 检测/坐标层增强；`InferenceBackend` 接口零变化，VLM/规划器/Harness 零改动 |
| 部署策略？ | 双模型共存：默认 `rfdetr_seg`，配置切 `onnx` 即回 YOLO；模拟模式强制 mock |

## 二、可行性评估（决策依据）

### 2.1 模型横向对比（2026-12 时点）

| 型号 | Mask AP (COCO) | 延迟 (T4/TensorRT) | 输入分辨率 | 参数量 | 许可 |
|------|-------|---------|-----------|--------|------|
| RF-DETR-Seg **Nano** | 40.3 | 3.4 ms | 312² | 33.6M | Apache 2.0 |
| RF-DETR-Seg Small~XL | 43~47 | 5~9 ms | 384~512² | - | Apache 2.0 |
| RF-DETR-Seg 2XL | 49.9 | 21.8 ms | 560² | - | Apache 2.0 |
| YOLOv11n-seg（对照） | ~32 | - | 640² | - | AGPL/商业 |

论文核心卖点：**Seg Nano 精度超 YOLOv11-Seg X-Large，同时快 4 倍**；DETR 一对一匹配
**无需 NMS**（后处理更简）。官方支持 INT8 静态量化导出（ONNX/OpenVINO/TensorRT）。

### 2.2 对本项目的四个影响

**① 定位精度收益（引入的核心理由）✅**
- 原管线用 **bbox 中心**做抓取点；物体被部分遮挡/出画时 bbox 中心偏移，**掩码质心**更稳
- 掩码做 **PCA 主轴分析** → 短轴方向 = 夹爪开合朝向：长条物体避免顺长轴夹取
  （Seeed reBot OBB 方案同思路）；单目+平面假设下这是**免费获得的姿态信息**

**② 开放词汇缺失——影响比直觉小 ⚠️→✅**
- 本项目检测目标（红色方块/蓝色方块/盒子）本就是 COCO 没有的自定义类，
  YOLOE 开放词汇与 RF-DETR 微调**反正都要定制训练**；RF-DETR 的 Roboflow
  微调工具链（DINOv2 骨干，小数据友好）恰是强项
- 仅当未来需求变为"VLM 说出任意物体名→直接检测"时，再补 YOLOE 后端

**③ NPU 算子兼容——必须实测的硬风险 ⚠️**
- CNN 系（YOLO/RTMDet）在 MediaTek Model Zoo 有官方收录；**ViT/DETR 图未收录**
- 路径 A（主线）：ONNX Runtime + NPU ExecutionProvider——能否挂上待 AIBOX 实测
- 路径 B（最大化 NPU）：NeuroPilot 转 TFLite 编译 MDLA——DETR 图能否完整编译无先例
- 兜底证据：Axera 已将 rf-detr-small 移植到自家 NPU（HF: AXERA-TECH），但做了
  **图切分**（NPU 前段 + Host 后处理）——说明部分算子可能需回退 CPU
- **CPU 兜底线**：Nano@384px 预估 100~300ms/帧，对抓取节奏（单周期秒级）可接受，
  只是不能做高帧率跟踪；保底替代品：MediaTek Model Zoo 的 RTMDet-Seg

**④ 量化掉点 ⚠️**
- RF-DETR 支持 INT8 导出，但边缘端 DETR 量化不稳定性有文献记录（HAL 2026）；
  部署前需在自采数据上验证掉点（预期 <2 AP）

### 2.3 决策

**验证式引入**：默认后端切 `rfdetr_seg`，保留 YOLO 后端为对照与回退。
AIBOX 实测三步走：PC 端 ONNX 跑通（掩码质心正确）→ AIBOX 测延迟（CPU EP 先行，
再试 NPU EP / MDLA）→ 同数据集三模型对比决策（RF-DETR-Seg vs YOLOv11-seg vs RTMDet-seg）。

## 三、落地实现（v0.3.0 实测记录）

### 3.1 架构与改动清单

```
inference/
├── base.py            RawDetection 增加 mask 字段（bool (H,W)，检测-only 后端为 None）
│                      MockBackend 输出 bbox 内切椭圆掩码（质心=框中心，联调确定性）
├── rfdetr_backend.py  ★ 新增 RFDetrSegBackend：DETR 解码（无 NMS）+ 掩码上采样
│                      双输出布局自动识别：A=logits+cxcywh（DINO 原始头）
│                      B=dets+labels（RF-DETR 官方导出风格）
│                      解码/映射拆为纯函数（decode_rfdetr_outputs 等），可脱离模型单测
├── onnx_backend.py    YOLO 后端不变（对照/回退路径）
perception/
├── detector.py        Detection 掩码透传 + locate_px()（掩码质心→bbox 中心回退）
│                      + grasp_axis_deg()（掩码 PCA 短轴，图像系角度 [-90,90)）
├── grounding.py       grasp_axis_to_base_deg()：图像系朝向 → 基座系平面角（y 翻转）
agent/
├── tools.py           _detect_target_point 改用 locate_px()；朝向角透传到日志与结果
config/
├── settings.py        InferenceConfig 默认值：backend="rfdetr_seg"，
│                      model_path="models/rfdetr_seg_nano.onnx"，input_size=384，
│                      新增 mask_threshold=0.5
```

**零改动**：VLM 客户端、三级规划器、SafetyHarness、机械臂通信/控制/夹爪、装配层结构。

### 3.2 定位策略（分层回退）

| 后端 | 定位点 | 抓取朝向 |
|------|--------|---------|
| rfdetr_seg / mock（分割） | 掩码质心（遮挡时比 bbox 中心稳） | PCA 短轴 → 基座系角度 |
| onnx / ccs1（检测-only） | bbox 中心 | 无（None，日志标注） |

模拟模式 e2e 坐标不变：对称椭圆掩码质心 == bbox 中心（测试回归保证），
红色方块仍定位到 (318.1, 13.6, 10)。

### 3.3 验证结果（2026-12-24）

| 用例 | 结果 |
|------|------|
| `uv run pytest` | **48 passed**（新增 RF-DETR 按名称解码 + 3 类陷阱 + 背景槽回归） |
| 合成 Layout A/B 解码 | ✅ top-1 类别/分数/xyxy/掩码全部符合契约 |
| `detect --simulate` | ✅ 方块 朝向=0°（竖长）、盒子 朝向=-90°（横宽），PCA 正确；mask=√ |
| `detect`（无模型） | ✅ fail-closed：`BackendNotReady: onnxruntime 未安装/模型不存在`，CLI 友好报错 |
| `run --simulate` 抓放 | ✅ 掩码质心定位，Habit/LLM 路径全通过 |
| **真模型契约验证**（COCO 预训练） | ✅ 布局/值域/延迟实测，见 §4.1 |

### 3.4 落地过程中修复的问题

1. **logits 类数误判**：自定义 3 类微调时输出 (1,Q,3)，初版用 `>4` 判断会误分类
   → 改为「==4 先判 boxes，>=2 再判 logits」的顺序敏感规则
2. 全局标签上下文（线程不安全）→ 重构为纯函数，labels 作为参数显式传递
3. CLI 推理异常直接抛 traceback → `main()` 统一捕获 `AIBOXError`，友好提示 + 退出码 1
4. **num_classes==3 形状歧义**（官方文档警告）：3 类微调时 logits 末维=3+1=4 与框末维相同，
   按形状匹配会**静默交换框与 logits** → 重构为「有名称一律按名称路由，仅无名合成数组走形状启发」
5. **背景槽语义**：微调模型（连续 0-based ID）最后一槽为背景（`background_class_id=-1` 剔除）；
   官方 COCO 预训练权重（稀疏 ID 91 槽）无背景槽（`None`，全部槽位为前景）
6. `detect` 命令重复加载模型（build_context 已 load）→ 移除冗余 `backend.load()`

## 四、模型导出与 AIBOX 部署指引

> **要识别自定义物体（红色方块/蓝色方块/盒子）？** 当前 COCO 预训练模型语义上不认识
> 这些类，必须微调——完整流程（采集规范/标注/训练/配置对齐/验证/常见问题）见
> **`docs/微调指南_RFDETR自训练3类.md`**，一键脚本 `scripts/train_rfdetr.py`。

### 4.1 导出（开发机，2026-12-24 实测完成 ✅）

**命令**（uv 一次性隔离环境，不污染项目 venv；权重下载需代理）：

```powershell
$env:HTTPS_PROXY = "http://<proxy>:3128"   # Roboflow CDN 直连不通，必须走代理
uv run --no-project --with "rfdetr[onnx]" python scripts/export_rfdetr.py
```

**流程**：`RFDETRSegNano()` 自动下载官方 COCO 预训练权重（128 MB，MD5 校验，
缓存于 `~\.roboflow\models\rf-detr-seg-nano.pt`）→ torch trace 导出 FP32 ONNX →
自动归位为 `models/rfdetr_seg_nano.onnx`（与 `InferenceConfig.model_path` 一致）。

**实测产物与契约**（scripts/check_model.py + 探针验证）：

| 项 | 实测值 | 说明 |
|----|--------|------|
| 文件 | `models/rfdetr_seg_nano.onnx`，126.9 MB（FP32） | opset 17，含分割头 |
| 输入 | `input [1,3,312,312]` | **Nano 官方分辨率 312**（配置已同步） |
| 输出 `dets` | `[1,100,4]` | **归一化 cxcywh**（实测值域 [0.05, 1.03]，轻微越界为 DETR 正常现象） |
| 输出 `labels` | `[1,100,91]` | ⚠ 名称有误导：实为**未激活 logits**，需 sigmoid |
| 输出 `masks` | `[1,100,78,78]` | 78 ≈ 312/4，原始 mask logits，后端内双线性上采样+阈值化 |
| CPU EP 延迟 | **~92 ms/帧**（x86 开发机，5 次均值） | 优于官方参考值 336 ms，AIBOX Arm CPU 待实测 |
| 91 槽语义 | COCO 稀疏 ID（slot≈COCO category id） | `background_class_id=None`；微调模型（连续 0-based ID）用 `-1`（背景槽原理见微调指南 §八附录） |

**重要限制（当前 COCO 预训练模型）**：
- 仅用于**验证导出/解码契约、测延迟、作微调底座**；COCO 90 类里没有
  「红色方块/蓝色方块/盒子」，合成色块场景 0 检出属预期（探针实测 top1 分数仅 0.069）
- 业务可用的 3 类检测**必须自采数据微调后重新导出**（命令同上，train 后 export），
  微调后保持 `InferenceConfig.background_class_id = -1`

**真图语义验证（2026-12-24 完成 ✅，scikit-image 自带真实照片 + COCO 官方经典图）**：
coffee 桌面照检出 cup 0.96 / spoon 0.94 / dining table 0.65（桌面掩码 93.7%）；
猫特写照检出 cat 0.95（掩码 76.1%）；宇航员照检出 person 0.97（掩码 40.6%）；
COCO val2017 经典图（000000039769，两只猫在床上）检出 **2×cat 0.94 + 2×remote(slot75) 0.87~0.89**
（图中真实存在的全部 4 个物体无一漏检）。
**91 槽 = COCO 稀疏 ID 实证**：slot47=cup、slot17=cat、slot1=person、slot67=dining table、slot75=remote。
解码链（归一化 cxcywh → sigmoid → top-k → 掩码上采样 → 帧映射）在真实内容上验证通过。

### 4.2 AIBOX 实测顺序

| 步骤 | 内容 | 通过标准 |
|------|------|---------|
| 1. CPU EP | ONNX Runtime CPU 跑 `aibox-demo detect` | COCO 权重：链路跑通无异常；微调后：输出 3 类目标，掩码/质心正确 |
| 2. 延迟基线 | 记录 CPU EP 单帧耗时 | ≤ 300ms/帧（抓取节奏可接受） |
| 3. NPU EP | `providers=["NPUExecutionProvider", ...]` 试挂 | 挂上且数值一致 → 记录延迟 |
| 4. MDLA 路径 | NeuroPilot 转 TFLite 编译（不兼容则图切分，参考 Axera 方案） | 全图卸载或明确切分边界 |
| 5. INT8 验证 | 自采数据对比 FP32/INT8 掩码 IoU 与掉点 | 掉点 < 2 AP |
| 6. 三模型对比 | RF-DETR-Seg vs YOLOv11-seg vs RTMDet-seg（同数据集） | 精度/延迟/工程成本三选一 |

### 4.3 切换与回退（仅配置）

```powershell
# 默认：RF-DETR-Seg
uv run aibox-demo detect

# 切回 YOLO（InferenceConfig: backend="onnx", model_path="models/yolo11n.onnx", input_size=640）
uv sync --extra onnx
# 修改 config/settings.py InferenceConfig 或装配处覆盖

# 无模型开发/测试：模拟模式（强制 mock 后端，零硬件）
uv run aibox-demo run --simulate
```

| 场景 | 建议后端 |
|------|---------|
| 抓取精度优先 / 长条物体 | `rfdetr_seg`（默认） |
| NPU 上 DETR 编译失败且不做图切分 | `onnx`（YOLO，Model Zoo 验证过） |
| 需要"VLM 说出任意物体名→直接检测" | 未来补 YOLOE 后端 |
| 离线开发 / CI | `mock` |

## 五、遗留事项（对齐评估文档风险表）

- **R-NPU（新）**：RF-DETR-Seg 在 Genio MDLA 的兼容性未验证——AIBOX 到位后按 4.2 节执行；
  在此之前默认后端在真机可能走 CPU EP（功能不受影响，延迟需实测）
- 朝向参数（grasp_axis_deg）已透传到 base 系，但模拟运动学（CartesianKinematics）
  不消费朝向——真机 `VendorKinematics` 接入后用于对齐夹爪旋转轴
- INT8 量化与图切分方案待 AIBOX 实测后回填本节
