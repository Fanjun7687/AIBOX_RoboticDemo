# 20261223_AIBOX_RoboticDemo

AIBOX 机器人演示项目：**VLM + Harness 智能体**——用户以**语音或文字**下达意图指令，系统听懂（ASR）、规划（VLM）、操作机械臂完成「抓取指定物体 → 放置指定位置」并复核。

- 硬件：MediaTek Genio Pro 5100（53T NPU）+ 原粒 CCS-1 加速卡（主线不依赖，见 `docs/可行性评估_VLM智能体.md`）
- 系统：Ubuntu ｜ Python 3.12 + uv ｜ Qwen3-VL-2B（VLM）+ Fun-ASR-Nano（语音）+ RF-DETR-Seg（检测）/ YOLO 备选
- 当前状态：**全链路真模型跑通**——ASR 语音（真麦克风已验证）+ VLM 规划/复核 + **RF-DETR 检测（第一轮微调完成：4 色方块，罗技过渡域，真机实测 4/4 检出 0.94+，segm mAP 0.90）**；真机接入点已预留（FAKRA 到货后二轮补采重训）

## 项目结构（src 布局）

```
src/aibox_roboticdemo/
├── main.py                 # CLI：run（智能体）/ detect（检测自检）/ calibrate（标定向导）
├── config/
│   └── settings.py         # 全量配置：相机/内参/串口/机械臂/夹爪/安全/推理/VLM/ASR
├── core/
│   ├── app.py              # 装配层 build_context + Application（REPL(含 voice 语音输入) / 单指令）
│   └── exceptions.py       # 异常体系（SafetyViolation/IKError/PlannerError...）
├── inference/              # ① 可插拔推理后端（业务只依赖接口；双模型共存）
│   ├── base.py             #   InferenceBackend + MockBackend（合成框 + 椭圆掩码）
│   ├── rfdetr_backend.py   #   RFDetrSegBackend（默认）：DETR 解码 + 实例掩码，无 NMS
│   ├── onnx_backend.py     #   OnnxRuntimeBackend（YOLOv8/11 解码 + NMS，对照/回退）
│   └── ccs1_backend.py     #   Ccs1Backend 占位（SDK 到位后实现，前置抛 BackendNotReady）
├── perception/             # ② 感知层
│   ├── camera.py           #   相机（Mock/v4l2），Eye-in-Hand 装臂
│   ├── detector.py         #   检测/分割封装：掩码质心定位 + PCA 抓取朝向
│   ├── calibration.py      #   内参 + Eye-in-Hand 开环手眼标定（AX=XB）+ 桌面平面
│   └── grounding.py        #   坐标链：像素→射线→桌面平面求交→base 系 3D 点（含朝向转换）
├── comm/                   # ③ 通信层（协议适配器模式，机械臂型号未定不阻塞）
│   ├── transport.py        #   Transport 抽象 + SerialTransport(pyserial) + MockTransport
│   ├── protocol.py         #   ArmProtocol 接口 + MockJson + GenericSerial（厂商协议占位）
│   └── mock_arm.py         #   模拟机械臂（夹爪 hold/closed 行为可脚本化）
├── robot/                  # ④ 控制层（位置式指令，开环位姿）
│   ├── kinematics.py       #   fk/ik 接口 + CartesianKinematics（模拟）；真机接 VendorKinematics
│   ├── controller.py       #   move_joints/observe/tcp_pose（指令 FK），全运动过 Harness
│   └── gripper.py          #   夹爪开合 + 角度回读 → 抓取双信号判定之一
├── agent/                  # ⑤ 智能体层
│   ├── vlm.py              #   VLM 客户端：Mock / OpenAI 兼容 HTTP / Genio CLI 封装
│   ├── asr.py              #   ASR 客户端：Mock / FunASR 本地服务（语音指令入口）
│   ├── planner.py          #   三级决策：Reflex(模板) → Habit(参数化) → LLM(JSON Schema)
│   ├── harness.py          #   SafetyHarness：工作空间/关节限位/步长校验，fail-closed
│   ├── tools.py            #   技能：pick_and_place / grasp_object / place_at / ...（双信号判定）
│   └── agent.py            #   VLMAgent 主循环
├── audio/                  # ⑤b 音频采集：麦克风录音 + 能量 VAD 判停（REPL voice 命令）
│   └── mic.py 
└── utils/                  # ⑥ 工具：日志、几何（旋转/齐次变换，单位 mm/deg）
```

## 运行逻辑

### 1) 指令入口（两条路，汇合同一点）

```
语音：REPL 输入 voice → 麦克风录音(能量 VAD 静音判停) → ASR 转写(Mock/FunASR)
        → 回显确认（回车执行 / r 重说 / n 取消）─┐
                                                ├─→ Application.run_command(text)
文字：--command "..." / REPL 直接输入        ─┘
```

### 2) 三级决策（Planner，成本递增）

| 级 | 匹配方式 | 延迟 | 示例 |
|----|---------|------|------|
| Reflex | 固定模板 | 亚秒，不调 VLM | 「复位/归零」→ move_to_observe；「抓起红色方块」→ grasp_object |
| Habit | 参数化模板 + 后缀清理 | 亚秒 | 「把红色方块放到盒子上面」→ pick_and_place(红色方块, 盒子) |
| LLM | 其余全部交 VLM 结构化规划（JSON Schema 约束，最多重试一次） | ~3s（GPU 实测） | 「请帮我把红色方块放回盒子里」→ 同上；「从盒子里拿到外面」→ 放到 盒子外面（相对位置） |

无法解析的指令由 LLM 输出 `task_done` 或规划器抛错 → 优雅汇报，不崩溃。

### 3) 技能执行（pick_and_place 全过程，每步运动先过 SafetyHarness）

```
移动到拍照位 → 拍照 + 检测/分割目标（掩码质心定位 + PCA 短轴抓取朝向）
  → Grounding 坐标还原（像素 → 射线 → 与桌面平面求交 → base 系 3D 点）
  → 悬停(+80mm) → 下降(+30mm) → 夹爪闭合
  → 双信号判定：① 夹爪角度回读（未完全闭合=夹住，25° > 22° 阈值）
              ② VLM 拍照复核（{"grasped": true}）
  → 任一失败：张爪回退 + 明确汇报（fail-closed）
  → 提升 → 定位放置点（同检测+还原）→ 下降(+60mm) → 张爪 → 退回 → 汇报
```

结果统一为 `[成功|skill/source]`（如 `[成功|pick_and_place/llm]`），source 记录走了哪级决策。

### 4) 模型与硬件全部配置解耦（业务代码零改动切换）

| 维度 | mock（默认，零依赖） | 真实（开发机已验证） | 真机（待硬件） |
|------|---------------------|--------------------|---------------|
| 指令入口 | 文字 / mock ASR 固定指令 | FunASR 服务 :8001 | Genio NPU 官方 ASR（待确认） |
| 规划/复核 | MockVLM 规则化返回 | Qwen3-VL 服务 :8000（GPU bf16） | `vlm.backend="cli"`（Genio 官方包） |
| 检测 | MockBackend 固定检出 | RF-DETR ONNX（**需微调**） | 微调权重导出 NPU 实测 |
| 相机 | MockCamera 合成帧 | — | `camera.backend="v4l2"`（FAKRA/GMSL） |
| 机械臂 | MockArmDevice 模拟 | — | 厂商 TCP 协议实现（见评估文档） |

真实后端通过 CLI 覆盖指定：`--vlm openai --asr funasr --detector mock`（`start_all.ps1` 已内置；`--simulate` 语义最强，压过任何覆盖强制全 mock）。mock 相机无法渲染抓取物理，真 VLM 复核由 `VLMSceneBridge`（`agent/vlm.py`，自动装配）把目标物渲染到夹爪上再判定。

**放置位置支持三级表述**（`agent/tools.py` `_resolve_place_point`，VLM 只出语义、像素定位仍归检测）：① 物体名（盒子）② 参照物+方位（盒子旁边/盒子外面/盒子左侧，参照点 + 80mm 方位偏移）③ 裸区域词（外面/桌上 → 预设暂放点）；不可定位时给出指导性报错。

## 快速开始（无需硬件）

**一键运行（推荐，自动拉起/复用模型服务）**——`scripts/start_all.ps1`（业务进程自动直连真实后端：`--vlm openai --asr funasr --detector mock`）：

```powershell
.\scripts\start_all.ps1                # 起 VLM(:8000)+ASR(:8001) 服务 → 进入交互 REPL（文字指令）
.\scripts\start_all.ps1 -Voice         # 同上，进入 REPL 后输入 voice 可对麦克风说话
.\scripts\start_all.ps1 -Verify        # 一键验收：跑语音全链路验证（无需人工说话，跑完自动退出）
.\scripts\start_all.ps1 -Command "把红色方块放到盒子上"   # 起 + 执行单条指令
.\scripts\start_all.ps1 -Simulate      # 纯模拟 REPL（跳过模型服务，零硬件零模型）
.\scripts\stop_all.ps1                 # 停止所有本地服务
```

**脚本特性**：
- **幂等**：端口已在监听就直接复用，不会重复拉起服务——反复执行安全
- **健康等待**：探针 /health 轮询，模型加载完成才放行（不盲等固定秒数）
- **日志落盘**：`logs/vlm_service.log`、`logs/asr_service.log`（已 gitignore）
- **模式横幅**：启动时打印当前分支（`[模式] …`），误入 REPL 一眼可辨

**手动分步**（了解各环节时用）：

```powershell
uv sync                                  # 安装依赖（模拟模式零硬件）
uv run aibox-demo run --simulate --command "把红色方块放到盒子上"
uv run aibox-demo run --simulate --command "帮我把蓝色方块移动到盒子那里"   # LLM 路径
uv run aibox-demo run --vlm openai --asr funasr --detector mock   # 手动直连已启动的模型服务（真实 VLM 规划/复核 + 真转写）
uv run aibox-demo run --simulate          # 交互 REPL（exit 退出，estop 急停，voice 语音输入）
uv run aibox-demo detect --simulate       # 检测自检（模拟帧 + mock 后端）
uv run aibox-demo detect                  # 用真实模型自检（默认 rfdetr_seg，需 models/ 下有模型）
uv run aibox-demo calibrate --simulate    # 生成模拟标定文件
uv run pytest                             # 67 个测试（几何/解码/标定/Harness/规划/CLI 装配/ASR/E2E）
```

语音指令链路（真实 ASR + 真实 VLM；服务可用 `start_all.ps1` 一键拉起，详见模型资产表）：

```powershell
uv run python scripts/verify_asr_e2e.py --asr funasr --audio tests/fixtures/asr_command_zh.wav
# 或交互式对麦克风说话：uv run aibox-demo run → 输入 voice（需 asr.backend 与麦克风）
```

> 麦克风报错排查（`Error querying device -1` 等）见 `docs/ASR接入评估_FunASR语音指令.md` §九——
> 首查 Windows 隐私设置（麦克风访问 + 允许桌面应用访问）；`asr.device` 可指定输入设备索引。

## 模型资产（3 个，~6.1GB，均已 gitignore）

| # | 模型 | 职责 | 位置/体积 | 部署形态 | 状态 |
|---|------|------|----------|---------|------|
| 1 | **Qwen3-VL-2B** | VLM：LLM 结构化规划 + 抓取复核（一个模型、两个调用点） | `models/qwen3vl-2b/` 4.0GB | 独立服务 :8000，GPU bf16（6.3GB 显存，文档 §2.1） | ✅ 已接入业务链路 |
| 2 | **Fun-ASR-Nano-2512** | ASR：语音指令转写（麦克风 → 文本） | `models/fun-asr-nano-2512/` 2.0GB | 独立服务 :8001，CPU（转写 2.6s/句，文档 §7.5） | ✅ 已接入业务链路 |
| 3 | **RF-DETR-Seg Nano** | 检测：实例分割定位（掩码质心 + PCA 抓取朝向） | `models/rfdetr_seg_nano.onnx` 132.9MB（✅ 第一轮微调版：4 类色块，segm mAP 0.90；COCO 版备份 `.bak`） | 业务进程内直接加载（ONNX，无服务） | ✅ 真机实测 4/4 检出（`scripts/detect_probe.py`） |

当前链路真实度：**语音 ✅ → 规划 ✅ → 复核 ✅ → 检测 ✅**（检测模型为第一轮微调版，真机探针 4/4 检出；业务链路真实画面待 FAKRA 接入——v4l2 分支已就绪；USB 后端为演示向可选项，已评估暂缓）。

## 设计要点

- **推理后端可插拔（双模型共存）**：`InferenceBackend` 接口下 **RF-DETR-Seg（默认）** 与 **YOLO** 双实现；前者实例分割带来掩码质心定位与 PCA 抓取朝向，后者随时配置切回；CCS-1 SDK 未到位为非阻塞项（前置抛 `BackendNotReady`）
- **感知-规划分工**：检测/分割模型管精确像素定位（掩码质心 > bbox 中心），VLM 管语义理解/任务规划/复核，杜绝 VLM 数坐标幻觉
- **三级决策**：常见指令走 Reflex/Habit 模板（亚秒级），新任务才唤醒 VLM——开发机 GPU 补丁后 LLM 规划实测 ~3s（曾 10~30s 的 CPU 瓶颈已解决，见 VLM 文档 §四.5）
- **开环手眼标定**：机械臂无关节回读 → 用指令关节角 FK 做标定与位姿推算；配套重复定位验收门槛（详见评估文档 R4）
- **抓取双信号判定**：夹爪角度回读（未完全闭合=夹住）+ VLM 拍照复核
- **安全 fail-closed**：所有运动先过 SafetyHarness（工作空间/关节限位/步长），任一失败立即中止

## 真机接入点（硬件到位后）

| 硬件 | 接入点 | 改动范围 |
|------|--------|---------|
| 机械臂 | 候选均为以太网 TCP/IP：实现选定厂商的 `ArmProtocol` + `TcpTransport`（三家匹配度评估见 `docs/机械臂通讯改造评估_TCP-IP.md`）；串口路径（`GenericSerialProtocol`）保留备用 | 1~2 个类 |
| 真机相机 | `config` 中 `camera.backend="v4l2"`（FAKRA/GMSL 链路，bring-up 检查单见摄像头文档） | 仅配置 |
| 检测模型 | 默认 RF-DETR-Seg：微调导出 ONNX 放 `models/`（导出与 NPU 实测指引见双模型文档；**识别自定义物体需微调，见微调指南**）；备选 YOLO：`inference.backend="onnx"` + `uv sync --extra onnx` | 配置 + 模型导出 |
| Qwen3-VL | `vlm.backend="cli"`（Genio 官方包）或 `"openai"`（vLLM） | 仅配置 |
| ASR | `asr.backend="funasr"` 指向 FunASR 服务（开发机同构）；真机部署方案（Genio NPU）待与厂商确认 | 配置 + 服务部署 |
| 手眼标定 | `aibox-demo calibrate`（真机流程指引见评估文档） | 产出 calibration.json |

## 文档

- `docs/可行性评估_VLM智能体.md` —— 完整需求可行性评估（v1.3，含风险表/路线/术语解释）
- `docs/代码落地记录.md` —— 架构落地与演进记录（v0.2.0 初版滚动更新：结构/验证/真机接入点/v0.3.x 时间线）
- `docs/双模型推理方案_RFDETR与YOLO.md` —— RF-DETR-Seg 评估与落地（v0.3.0，默认后端切换/导出指引/NPU 实测路线）
- `docs/微调指南_RFDETR自训练.md` —— 自采数据微调 5 类：红/蓝/绿/原木方块 + 盒子（第一轮暂无盒子按 4 类训练，见指南 §2.4；采集规范/标注/训练/验证全流程）
- `docs/概念解析_训练域与推理域.md` —— 「训练域=推理域」方法论：域的定义/漂移机制/本项目实测证据（COCO 0.069 vs 罗技域 4/4 检出）/FAKRA 二轮依据/速查清单
- `docs/VLM接入验证_Qwen3-VL-2B本地.md` —— 真实 Qwen3-VL-2B 接入验证（本地服务/规划与复核实测/真机路线）
- `docs/摄像头接入_FAKRA_GMSL.md` —— Eye-in-Hand 相机（FAKRA/GMSL，MAX96717 串行器）：V4L2 配置/bring-up 检查单/故障排查
- `docs/机械臂通讯改造评估_TCP-IP.md` —— 机械臂串口→TCP/IP 改造评估（三家候选对比/改动面/技术要点，结论：架构零重构）
- `docs/ASR接入评估_FunASR语音指令.md` —— 语音指令 ASR 接入（Fun-ASR-Nano-2512）：评估+实施记录（**真麦克风 voice 交互已人工验证**，CPU 转写 2.6s/句；§九 麦克风排查表）
- `docs/AIBOX_方案评估.md` —— 整体方案评估（开发思路/硬件需求清单/模型模块/运行逻辑/风险与建议；附代码现状核对，基准提交 `1d9bf0d`）
