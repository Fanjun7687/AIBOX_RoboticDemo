# ASR 接入评估：Fun-ASR-Nano-2512 语音指令（v0.1）

> 2026-12-25 ｜ 依据：AIBOX 支持 mic；目标模型 Fun-ASR-Nano-2512（通义百聆 2025-12-17 发布）
> ｜ 结论先行：**完全可行，改动面全项目最小**——业务链路的指令入口本来就是纯文本
> `str`，ASR 只需在入口前完成「语音→文字」，VLM 规划及之后的一切零改动。
> 预估工作量 ~3 人日；最大风险是显存共存（有 CPU 起步方案兜底）。

## 一、为什么改动面小：指令入口是纯文本

现有链路的指令消费点（已核对源码）：

```
用户
 ├─ run --command "把红色方块放回盒子里"     ← main.py:41
 └─ REPL: input("> ")                        ← core/app.py:141
        ↓ 纯文本 str
   Application.run_command(instruction)      ← core/app.py:125  ★ 唯一入口
        ↓
   Planner.plan(instruction)                 ← agent/planner.py:74（Reflex/Habit/LLM 三路）
        ↓
   （LLM 路）VLM 结构化规划 → 抓取执行 → VLM 复核 …   ← 全部不动
```

**ASR 插在 `input("> ")` 与 `run_command(text)` 之间**：mic → 采集 → VAD 判停 →
ASR 转写 → 文本回显确认 → 进现有链路。RobotController / 安全门控 / grounding /
相机 / VLM 服务一行不改。

与 VLM 接入完全同构，可以复制整套模式：

| VLM 已趟过的路 | ASR 原样复用 |
|---------------|-------------|
| 专用 venv（`.venv-vlm`，不污染业务环境） | `.venv-asr`（funasr/torch 依赖独立） |
| `scripts/serve_qwen_vl.py` 本地服务 | `scripts/serve_fun_asr.py` |
| ModelScope/hf-mirror 国内下载 | ModelScope 直连（FunAudioLLM 官方仓库） |
| mock 后端先行、单变量验证 | `MockAsrBackend` 先打通管道再换真模型 |
| 健康探针 + 服务常驻 | 同款 |

## 二、模型情况（Fun-ASR-Nano-2512）

| 项 | 数据 |
|----|------|
| 出品 | 通义百聆 FunAudioLLM，2025-12-17，ModelScope `FunAudioLLM/Fun-ASR-Nano-2512` |
| 架构 | 端到端（audio encoder + LLM decoder），0.8B 参数 |
| 语言 | 中/英/日 + **7 方言、26 口音**（演示场景抗噪/抗口音是卖点） |
| 精度/显存 | FP16 约 4GB 显存（官方数据）；int8 量化约 1~2GB |
| 部署 | 完全本地化；FunASR 工具包加载，或第三方 WS 服务封装（GitHub 有现成 Docker 方案） |
| 权重体积 | 约 1.6GB（fp16，0.8B 参数） |

## 三、资源预算与共存方案（关键决策点）

RTX 3060 12GB 的账：VLM bf16 常驻 6.3GB + ASR FP16 4GB = **10.3GB，能塞但很紧**
（碎片/峰值可能 OOM）。三个方案按推荐排序：

| 方案 | 显存 | 转写延迟¹ | 适用 |
|------|------|----------|------|
| **A. ASR 跑 CPU（推荐起步）** | 0 | ~2-5s/句 | 开发机验证全链路；演示对 2-5s 完全无感 |
| B. ASR int8 量化上 GPU | ~1-2GB（与 VLM 共存） | <1s | 方案 A 验证后升级 |
| C. ASR FP16 按需加载/释放 | 与 VLM 分时复用 | 加载 20-40s | 不推荐（每次语音输入等半分钟，体验差） |

¹ 以一句话 3~5s 音频计；0.8B 端到端模型 CPU 推理为估计值，待实测校准。

> 真机（Genio NPU）侧：0.8B 上 NPU 待与 AIBOX 厂商确认官方 ASR 方案；
> 退路是 Paraformer-small 级别模型（funasr 生态内换 checkpoint，接口不变）。

## 四、新增组件清单（业务代码零改动的实现路径）

```
新增                                    作用
─────────────────────────────────────────────────────────────
src/aibox_roboticdemo/agent/asr.py      AsrClient 抽象 + MockAsrBackend + FunAsrBackend(HTTP)
src/aibox_roboticdemo/audio/mic.py      sounddevice 采集 16kHz PCM + VAD 端点检测
scripts/serve_fun_asr.py                ASR 服务（与 serve_qwen_vl.py 同构；CPU/GPU 可配）
config.settings.AsrConfig               backend=mock|funasr, sample_rate=16000, vad_tail_ms …
main.py --voice / REPL voice 命令       语音输入模式（识别文本回显 → 回车确认或 r 重说）
tests/test_asr.py                       mock 契约测试
.venv-asr/ + docs 部署章节              依赖隔离与文档
```

- **VAD 判停**是体验关键（"说完了"怎么判定）：静音尾部超时（如 800ms）可配；
  funasr 生态自带 VAD 模型（FSMN-VAD）可选，起步用简单能量 VAD + 超时即可
- **回显确认**（识别文本打出来，用户回车确认 / `r` 重说）把 ASR 错识别的代价
  从「机械臂做错事」降为「按个 r」——演示场景强烈建议保留
- mic 采集用 `sounddevice`（跨平台，开发机 Windows 先打通，真机 Linux 换设备号）

### 4.1 交互触发模式：要不要唤醒词（KWS）

唤醒词不是 ASR 链路的必需件，而是「触发门」三选一：

| 模式 | 交互 | 误触发风险 | 成本 | 适用 |
|------|------|-----------|------|------|
| 按键说话（默认） | REPL 按回车 → 说话 → 判停转写 | 零 | 0 | 开发验证；操作员在电脑旁的演示 |
| 持续监听 + 唤醒词 | 喊唤醒词 → 应答 → 说话 | 低 | +0.5~1 人日 | **免提演示**；真机开放环境 |
| 持续监听 + 纯 VAD | 有人声就转写 | 高（观众交谈全被转写） | 0 | 不推荐 |

- **资源上不存在"必须唤醒词"的理由**：ASR 本就按需启动，常驻的只是 KWS
  小模型（CPU <5%、零显存）；唤醒词解决的是**误触发**，不是省资源
- 回显确认能兜住误转写的执行风险，但兜不住"频繁醒来刷屏"的体验——
  开放环境持续监听必须加唤醒词（+回显确认 = 双重门控）
- 选型：**sherpa-onnx KWS**（开源、拼音序列自定义唤醒词、误唤醒阈值可调）；
  备选 funasr 关键词检测模型；Porcupine 商业授权无必要
- 状态机放业务进程 `audio/mic.py`（唤醒应答/超时回 IDLE 是交互逻辑，不进 ASR 服务）：
  `IDLE --唤醒词--> 录音+VAD --判停--> 转写 --回显确认--> 执行 --> IDLE`
- 建议唤醒词："你好小盒"（呼应 AIBOX 项目名）
- **路径**：按键说话先行 → 免提需求出现时加唤醒词；架构零返工
  （唤醒词只是把"按回车"换成"喊一声"，AsrClient/VAD/回显确认全不动）

## 五、端到端延迟预算（语音 → 动作完成）

| 环节 | 预估 | 实测（2026-12-25，CPU） |
|------|------|------------------------|
| 用户说话 | 3~5s | — |
| VAD 判停 | ~0.8s | — |
| ASR 转写（CPU） | 2~5s（GPU <1s） | **2.6s**（FunASR 真模型） |
| 规划（Habit 模板 ~0ms / LLM 路 2.1s，GPU 已优化） | 0~2.1s | 3.0s（LLM 路） |
| 抓取执行 + VLM 复核 | ~5-8s | ~2s（mock 臂） |
| **合计** | **~11-21s** | **~8.4s**（不含说话），演示节奏可接受 ✅ |

## 六、风险表

| 风险 | 等级 | 缓解 |
|------|------|------|
| VLM+ASR 同 GPU 显存 OOM | 中 | 方案 A 起步（CPU）；量化后共存（方案 B） |
| 演示环境噪声 / 远场音质差 | 中 | 桌面近讲麦克风；回显确认兜底；Fun-ASR 口音鲁棒性本身是强项 |
| VAD 误判（说到一半截断） | 中 | 尾部超时可配 + 回显确认重说 |
| funasr/torch 与业务依赖冲突 | 低 | `.venv-asr` 隔离（同 `.venv-vlm` 模式） |
| 开放环境误触发（无唤醒词裸奔） | 中 | 持续监听模式必须配唤醒词（§4.1）+ 回显确认双重门控 |
| 真机 Genio NPU 跑 0.8B | 待验证 | 问 AIBOX 厂商官方 ASR 方案；退路 Paraformer-small |
| Fun-ASR-Nano 推理细节（fp16 显存/CPU 速度）为二手数据 | 低 | 部署时实测校准本文档 |

## 七、实施顺序（单变量验证纪律）

1. **管道先行（mock）✅ 已完成（2026-12-25）**：`MockAsrBackend` + mic 采集 + VAD +
   REPL voice 模式 + `verify_asr_e2e.py` 全链路验证——检测/相机/机械臂保持现状，
   VLM 规划/复核为真实 Qwen3-VL，`[成功|pick_and_place/llm]` 全绿
2. **真模型 ✅ 已完成（2026-12-25，同日）**：`.venv-asr` + `serve_fun_asr.py` +
   `FunAsrBackend` 全链路打通——CPU 转写 2.6s/句，`[成功|pick_and_place/llm]` 全绿
   （详见 §八 实测）
3. **升级项（可选）**：int8 量化上 GPU 与 VLM 共存（CPU 2.6s 已够用，优先级降）；
   FSMN-VAD 替换能量 VAD
4. 文档：本文档随实施滚动更新（§八 实测记录）

## 七点五、已落地的代码结构（2026-12-25）

```
src/aibox_roboticdemo/
  agent/asr.py           AsrClient 抽象 + MockAsr + FunAsr(HTTP) + create_asr 工厂
  audio/mic.py           record_until_silence（能量 VAD 判停）+ frame_rms/speech_end_index（纯函数可测）
  config/settings.py     AsrConfig（backend=mock|funasr / 采样率 / VAD 阈值与尾静音 / 超时）
  core/app.py            REPL voice 命令：录音 -> 转写 -> 回显确认(回车/r/n) -> run_command
scripts/
  serve_fun_asr.py       FunASR 本地服务（与 serve_qwen_vl.py 同构；/health + /v1/asr/transcribe）
  verify_asr_e2e.py      语音指令链路验证驱动（与 verify_vlm_e2e.py 并列）
tests/test_asr.py        8 项：mock 契约 / HTTP 客户端(本地 stub) / VAD 纯逻辑 / 工厂
```

**日常用法**：

```powershell
# 验证脚本（mock ASR，检测保持 mock，VLM 规划/复核真实）
uv run python scripts/verify_asr_e2e.py

# 交互式语音输入（开发机真麦克风；需要 VLM 服务已在 8000 端口）
uv run aibox-demo run     # 进入 REPL 后输入 voice 命令：说话 -> 自动判停 -> 回车执行 / r 重说
```

**FunASR 真模型**（✅ 已实测，2026-12-25）：

```powershell
# 一次性搭建（已完成）：funasr 1.4.30 + torch 2.16.0+cpu + modelscope
uv venv .venv-asr --python 3.12
uv pip install --python .venv-asr\Scripts\python.exe torch torchaudio "funasr>=1.2" modelscope

# 模型下载（已完成）：2.15GB -> models/fun-asr-nano-2512/（gitignore）
.venv-asr\Scripts\python.exe -c "from modelscope import snapshot_download; snapshot_download('FunAudioLLM/Fun-ASR-Nano-2512', local_dir='models/fun-asr-nano-2512')"

# 启动服务（加载 ~30s；默认 CPU :8001）
.venv-asr\Scripts\python.exe scripts/serve_fun_asr.py
```

服务就绪后跑语音全链路：

```powershell
uv run python scripts/verify_asr_e2e.py --asr funasr --audio tests/fixtures/asr_command_zh.wav
```

注意事项：
- funasr>=1.2 已内置 FunASRNano 模型类，直接本地路径加载（无需官方示例的 remote_code）
- `MODEL.generate(..., language="中文", itn=True)`：itn 标点恢复会在句尾加句号，
  LLM 规划不受影响
- 首次加载日志 `Loading remote code failed: model` 为 funasr 内部探测的无害告警

## 八、实测记录（实施后回填）

- [x] **mock 管道 e2e（2026-12-25）**：`verify_asr_e2e.py` →
      `[成功|pick_and_place/llm] 已放置到 盒子`——合成语音 PCM → MockASR 固定指令 →
      真实 Qwen3-VL LLM 规划 `{'object': '红色方块', 'location': '盒子'}` →
      mock 检测定位 → 抓取（25°>22° 判持物）→ 真实 VLM 复核 → 放置。
      ASR 文本与打字输入完全同路（`run_command`），业务侧零改动 ✅
- [x] 60 项测试全绿（52 + 8 ASR 新增：mock 契约 / HTTP stub / VAD 纯逻辑 / 工厂）
- [x] **FunASR 真模型 e2e（2026-12-25，CPU）**：
  - 模型：ModelScope `FunAudioLLM/Fun-ASR-Nano-2512`（2.15GB，21 文件，3 分钟下完）
    → `models/fun-asr-nano-2512/`（已 gitignore）；架构 = SenseVoiceSmall 编码器
    + Qwen3-0.6B decoder（config.yaml），**funasr 1.4.30 已内置模型类，无需 remote_code**
  - 环境：`.venv-asr`（torch 2.16.0+cpu / funasr 1.4.30 / modelscope 1.40.3）
  - 服务：加载 30s，`/health` OK（device=cpu）
  - **测试语音**：Windows TTS（Microsoft Huihui zh-CN）合成指令
    「请帮我把红色方块放回盒子里」→ `tests/fixtures/asr_command_zh.wav`
    （122KB，16kHz/16bit/mono，可复现测试资产）
  - **转写实测：2.6s/句（CPU）**——比 §五 预估（2~5s）更快，itn 标点恢复正常
    （输出带句号）；LLM 规划不受句尾标点影响
  - **全链路**：TTS 语音 → FunASR 转写（2.6s）→ 真实 Qwen3-VL LLM 规划（3s）→
    mock 检测抓取 → 真实 VLM 复核 → `[成功|pick_and_place/llm] 已放置到 盒子` ✅
- [ ] GPU int8 显存实测（与 VLM 6.3GB 共存；当前 CPU 2.6s 已满足演示节奏，优先级降）
- [x] **真麦克风 REPL voice 全链路（2026-12-25 人工验证通过）**：`start_all.ps1` → REPL
      → `voice` → 对麦克风说指令 → FunASR 真转写 → 回显确认 → 抓放执行 ✅
      （途中定位并修复 Windows 麦克风隐私开关导致的设备枚举失败，见 §九 排查表；
      同日 REPL 修入设备异常包装与意外异常兜底，外设问题不再击穿主程序）
- [ ] sherpa-onnx KWS 唤醒词实测（"你好小盒"：唤醒率/误唤醒，免提模式启用时）

## 九、麦克风排查（voice 模式报错对照）

voice 报 `Error querying device -1` / `麦克风打开失败` 时的定位路径（2026-12-25 实测记录）：

| 现象 | 原因 | 处置 |
|------|------|------|
| 设备枚举里**只有输出**、无任何输入（MME/WASAPI 层） | Windows 麦克风隐私开关关闭，应用层被隐藏输入设备 | 设置 → 隐私和安全性 → 麦克风：开「麦克风访问」+「允许桌面应用访问麦克风」 |
| 枚举有输入但默认索引 -1 报错 | 系统未设默认输入设备 | 设置 → 系统 → 声音 → 输入：选择麦克风并设为默认 |
| WDM-KS 底层可见输入但打开报 `Blocking API not supported` | sounddevice 阻塞读不支持 WDM-KS hostapi，无法绕过 | 同上两项（只能修权限/默认设备，指定 WDM-KS 索引无效） |
| 能录音但识别为空/截断 | 麦克风增益低，RMS 低于阈值 | 调 `asr.vad_rms_threshold`（默认 300，按环境标定） |

配套代码防护（同日）：`mic.py` 设备层异常包装为 `AsrError`（附输入设备枚举 + 上表提示，
`AsrConfig.device` 可指定索引）；`app.py` `_voice_input` 捕获意外异常，REPL 不再被外设错误击穿。
