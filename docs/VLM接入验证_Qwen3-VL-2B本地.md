# VLM 接入验证：Qwen3-VL-2B 本地部署（v0.3.1）

> 2026-12-24 实测完成 ✅ ｜ 2026-12-25 GPU 部署完成（带图调用 28s → 1.1s）✅
> ｜ 结论：**真实 Qwen3-VL-2B 已接入业务链路，全流程跑通**
> （视觉理解 / LLM 结构化规划 / 抓取复核三个调用点全部为真实推理）

## 一、架构与部署形态

```
业务链路 (.venv, uv 管理)                  模型服务 (.venv-vlm, 独立进程)
┌─────────────────────────┐   HTTP    ┌──────────────────────────────┐
│ OpenAICompatVLMClient ──┼──────────►│ scripts/serve_qwen_vl.py     │
│ (agent/vlm.py, 现有代码) │  127.0.0.1│  transformers Qwen3-VL-2B    │
└─────────────────────────┘  :8000/v1 │  bf16 驻显存 ~6.3GB          │
                                      └──────────────────────────────┘
```

- **零生产代码改动接入**：走的就是真机将用的 OpenAI 兼容路径（真机换 vLLM serve
  或 Genio 官方 cli 后端，仅改 `VLMConfig`，业务代码不动）
- 模型：`Qwen/Qwen3-VL-2B-Instruct`，4.1GB（hf-mirror 国内直连 5.5 分钟），
  本地 `models/qwen3vl-2b/`（已 gitignore）
- GPU 加载 ~40s（bf16，显存 ~6.3GB / RTX 3060 12GB）；CPU 部署见 §2.2

## 二、部署与运行指令（本地三个模型）

**本地三个模型**（全项目模型资产见 README「模型资产」节）：

| 模型 | 位置 | 用法 |
|------|------|------|
| Qwen3-VL-2B（VLM） | `models/qwen3vl-2b/`（4.0GB） | 需先启动本地 HTTP 服务 |
| Fun-ASR-Nano-2512（ASR） | `models/fun-asr-nano-2512/`（2.0GB） | 需先启动本地 HTTP 服务（见 `docs/ASR接入评估_FunASR语音指令.md` §7.5） |
| RF-DETR-Seg Nano（检测） | `models/rfdetr_seg_nano.onnx`（127MB） | 业务代码直接加载，无需服务 |

### 2.1 GPU 部署（推荐，本机 RTX 3060 12GB 实测）

专用 GPU venv（一次性搭建，约 6GB 磁盘）。**为什么不能用 `uv run --with torch`**：
PyPI 上 Windows 的 torch 轮子一律是 `+cpu` 构建（CUDA 版只发布在 PyTorch 官方索引），
`torch.cuda.is_available()` 恒为 False——这就是"有 GPU 却 CPU 加载"的原因。

```powershell
# 一次性搭建（CUDA 标签按驱动选：本机驱动 CUDA 13.3 → cu130；cu128 亦可）
uv venv .venv-vlm --python 3.12
uv pip install --python .venv-vlm\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu130 "torch==2.9.1+cu130" torchvision
uv pip install --python .venv-vlm\Scripts\python.exe "transformers>=4.57,<5" pillow
```

- transformers 锁 4.57.*（Qwen3-VL 支持的引入版本，与 torch 2.9 同代；5.x 未验证）
- 启动后显存占用 ~6.3GB，权重加载 ~40s

```powershell
# 启动服务（后台常驻）——方式一：直接用 venv 解释器
.venv-vlm\Scripts\python.exe scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000

# 方式二：用 uv 复用该环境（等价；--active 复用 VIRTUAL_ENV 指向的环境）
$env:VIRTUAL_ENV = "$PWD\.venv-vlm"
uv run --active python scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000
```

注意 `uv run --python .venv-vlm\Scripts\python.exe` **无效**（uv 会新建隔离环境
而非复用 venv 的包，torch 找不到）；必须走 `--active` 或直接调 venv 解释器。

服务日志出现 `[补丁] vision patch_embed: Conv3d -> addmm` 属正常——绕过 ATen
`slow_conv_dilated3d` 慢速回退（见 §四.5），否则带图调用约 28s。

### 2.2 CPU 部署（备选，无 GPU 时）

```powershell
uv run --no-project --with torch --with torchvision --with "transformers>=4.57" ^
    --with pillow python scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000
```

⚠ 依赖坑：`transformers` 加载 Qwen3-VL 的 processor **必须装 torchvision**
（Qwen3VLVideoProcessor 硬依赖），报 ImportError 即是缺它。

### 2.3 业务链路验证（窗口 2，按需三选一）

```powershell
# A. 真实 VLM + mock 检测（当前主验证场景，推荐）
uv run python scripts/verify_vlm_e2e.py

# B. 真实 VLM + 真实检测模型（两个模型都上）
uv run python scripts/verify_vlm_e2e.py --detector rfdetr_seg

# C. 只测检测模型（VLM 不参与，最快自检）
uv run python -m aibox_roboticdemo.main detect
```

⚠ **场景 B 当前会 fail-closed（设计内行为，非故障）**：`--detector rfdetr_seg`
加载的是 COCO 预训练权重，不认识「红色方块」，会在检测步报
「未检测到目标: 红色方块」后安全退出。B 场景现在能验证的是「真检测模型正确接入
链路」。检测真正生效需先按 `docs/微调指南_RFDETR自训练3类.md` 微调：

```powershell
uv run --no-project --with "rfdetr[train,onnx]" python scripts/train_rfdetr.py --dataset datasets/blocks_seg
```

微调后同一条 `--detector rfdetr_seg` 命令即为「VLM + 检测双真」链路。

> 注：CLI 主入口 `aibox-demo run` 的 VLM 走配置默认值（mock）；要用真 VLM 需走
> 驱动脚本 `verify_vlm_e2e.py`（已设 `vlm.backend="openai"` 指向 127.0.0.1:8000）。

### 2.4 双环境设计说明（`.venv` vs `.venv-vlm`）

两个环境服务两套互不相干的依赖，是刻意的隔离，不是遗留垃圾：

| | `.venv`（业务） | `.venv-vlm`（VLM 服务） |
|---|---|---|
| 谁创建 | uv 按 `pyproject.toml` + `uv.lock` 自动管理 | 手动一次性搭建（§2.1） |
| 内容 | onnxruntime、opencv、pyserial、pytest 等，**无 torch** | torch 2.9.1+cu130、torchvision、transformers 4.57.6 |
| 作用 | CLI/检测/agent/测试（48 tests） | 本地起 Qwen3-VL 的 OpenAI 兼容服务 |
| 体积 | 常规 | ~6GB（CUDA torch 一家约 3GB） |
| 去向 | 跟项目部署到 AIBOX 真机 | 仅本开发机（真机走 Genio NPU，见 §五） |

**不合并的原因**：

1. **CUDA torch 进不了 `.venv` 的解析体系**：`.venv` 由 uv 从 PyPI 解析，而
   PyPI 的 Windows torch 一律 `+cpu`；要拿 CUDA 版必须给项目加 PyTorch 索引，
   会连带影响全部依赖的解析，并给每个安装环境（含无 N 卡的）强塞 3GB CUDA 栈。
2. **版本锁互不干扰**：VLM 服务是实证出的脆弱组合（transformers 锁 4.57.*、
   torch 2.9.1+cu130、依赖 §四.5 的 Conv3d 补丁）；混入项目 venv 后，任何一次
   `uv sync` / `uv add` 都可能悄悄破坏该组合。
3. **生命周期不同**：`.venv` 以后原样部署到 AIBOX 真机；`.venv-vlm` 到真机上
   即无用（换 Genio 官方包/NPU），分开则换机器不用背无用的 CUDA 环境。

这与训练/导出走 `uv run --no-project --with "rfdetr[train,onnx]"` 隔离环境是
同一原则：**重依赖、非业务的栈不进项目 venv**。`.venv-vlm` 是该模式的持久化
变体——因为 CUDA 索引无法通过 `uv run --with` 一行命令表达（find-links/
extra-index 实测均不可行），必须持久 venv + `uv pip install --index-url`。

若未来要统一：在 `pyproject.toml` 用 `[tool.uv.sources]` 将 torch 单独指向
PyTorch 索引并做成可选依赖组（`uv sync --extra vlm-gpu` 按需安装）——代价是
锁文件膨胀、解析变复杂，demo 阶段不划算，规范化部署时再做。

**日常心智模型**：业务一律 `uv run ...`（自动用 `.venv`）；只有「起本地 VLM
服务」这一件事碰 `.venv-vlm`。

## 三、实测结果（2026-12-24，i7-12700 + RTX 3060 12GB）

| 调用点 | CPU float32 | GPU bf16（补丁前） | **GPU bf16（补丁后）** |
|--------|------------|-------------------|----------------------|
| 视觉 sanity（带图） | 25.3s | 30.1s | **4.8s**（含首次预热） |
| **抓取复核**（带图） | 19~22s | 27~30s | **1.1s** |
| **LLM 结构化规划**（纯文本） | 10~16s | 2.1s | **2.1s** |

规划指令："请帮我把红色方块放回盒子里"（不匹配任何模板 → LLM 路径），
真实 VLM 响应：`{"skill": "pick_and_place", "params": {"object": "红色方块", "location": "盒子"}}` ✅
抓取复核响应：`{"grasped": true}` ✅

端到端结果：`[成功|pick_and_place/habit]` 与 `[成功|pick_and_place/llm]`
——定位(px→base)→下降→夹爪闭合(25°>22° 判持物)→**真实 VLM 复核确认**→提升→
定位盒子→放置，全链成功，资源干净释放。

## 四、过程中修复/发现的问题

1. **LLM 规划选错技能（生产改进，已修复）**：`_llm_prompt` 原来只列技能名不给定义，
   2B 模型把"放回盒子里"规划成 `place_at`（仅放置）而非 `pick_and_place`。
   → planner.py 提示词补一行技能语义定义后，规划正确。48 项测试回归通过。
2. **mock 世界对真实 VLM 不透明（测试脚手架解决）**：复核时 mock 相机帧里方块躺在
   桌上、无夹爪，真实 VLM 诚实回答 `{"grasped": false}` → fail-closed（机制正确，
   但无法演示成功路径）。`scripts/verify_vlm_e2e.py` 里的 `VLMSceneBridge`：
   仅拦截复核调用——把目标物从桌面抹掉、渲染臂杆+爪指+被夹持物、裁剪放大、
   随图附场景图例说明。规划等其余调用原样透传。**真机无此问题**（真实照片天然
   含夹爪与物体），此桥仅为 mock 联调脚手架。
3. **CPU 延迟**：每次 VLM 调用 10~25s（2B float32）。提速路径：
   ① 本机 3060 GPU 部署（见 §2.1，补丁后带图 1.1s）；
   ② AIBOX 真机 Genio NPU 官方包（主线）。
4. **GPU 环境缺 opencv（已修）**：服务脚本曾用 cv2 解码 base64 图像，
   GPU venv 未装 opencv → HTTP 500。已改为 PIL 原生解码（零 opencv 依赖，
   CPU/GPU 环境通吃）。
5. **Conv3d 慢速回退（GPU 性能真凶，已修）**：Qwen3-VL 视觉塔 patch embed 的
   非重叠 Conv3d（kernel=stride=(2,14,14)）在本机（RTX 3060 / cu130 轮子）
   被 ATen 路由到 `slow_conv_dilated3d` 纯 PyTorch 实现——profiler 实证
   `cudaMemcpyAsync` 122.9 万次小拷贝，单次 prefill 27.7s（解码本身仅
   ~36ms/token）。`serve_qwen_vl.py` 加载后将该层替换为等价 addmm
   （非重叠 patch 卷积数学上就是线性投影），带图调用 **28s → 1.1s（25 倍）**。
   纯文本路径无卷积，不受影响。

## 五、真机路线（不变）

| 部署形态 | 配置 | 说明 |
|---------|------|------|
| Genio 官方包（主线） | `VLMConfig.backend="cli"`（`CliVLMClient` 已就绪） | Qwen3-VL-2B/4B 走 NPU，封装官方 mllm_llava 进程 |
| vLLM（如 Genio 可跑） | `backend="openai"` | 与本次验证完全同路径 |
| 云端/网关（调试桥） | `backend="openai"` + 远程 base_url | 无硬件时联调业务逻辑 |

## 六、遗留事项

- 检测器切换已命令行化：`verify_vlm_e2e.py --detector rfdetr_seg`（默认 mock）。
  当前为 COCO 预训练权重时该场景 fail-closed（见 §二）；按
  `docs/微调指南_RFDETR自训练3类.md` 微调后即为「VLM + 检测双真」链路
  （届时 VLMSceneBridge 可直接删除——真实照片不需要场景渲染）
- VLM 服务为进程常驻（GPU 版显存 ~6.3GB / CPU 版内存 ~9GB），不用时结束进程：
  `Get-NetTCPConnection -LocalPort 8000 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }`
- 本文档性能数据基于 transformers 4.57.6 + torch 2.9.1+cu130；升级版本后
  §四.5 的 Conv3d 回退问题可能变化，若带图变慢优先检查 profiler 中是否
  重现 `slow_conv_dilated3d`
