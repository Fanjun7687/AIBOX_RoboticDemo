# 摄像头接入：FAKRA / GMSL（MAX96717）Eye-in-Hand（v0.3.2）

> 2026-12-25 ｜ 结论：**GMSL 链路在用户态就是标准 V4L2 设备，摄像头代码已按此改造完成**
> （配置层新增 fourcc / num_buffers / warmup_frames，错误路径补全诊断信息；52 项测试通过）

## 一、链路拓扑与用户态视角

```
工业相机 (FAKRA 口)                        AIBOX 主板 (Genio)
┌──────────────────────┐              ┌─────────────────────────────┐
│ 图像传感器            │   FAKRA 同轴  │ 解串器 (MAX9296/96712 等)    │
│  └─ MAX96717 串行器 ──┼═══GMSL2═════►│  └─ MIPI CSI-2 → Genio ISP  │
│     (相机端, I2C 受控) │  3/6Gbps     │     └─ /dev/videoX (V4L2)   │
└──────────────────────┘              └─────────────────────────────┘
```

- **MAX96717 是 GMSL2 串行器**（CSI-2 to GMSL2，前向 3/6Gbps、反向 187.5Mbps；
  ADI datasheet 确认）。**主板端解串器必须是 GMSL2 生态**（MAX9296A/MAX96716A/B/
  MAX96712 等，或 GMSL3 解串器跑 GMSL2 模式）——选型/采购时确认这一条
- **带宽预算无忧**：1080p30 UYVY ≈ 1Gbps，6Gbps 链路余量 5 倍以上
- MAX96717 由主板解串器驱动通过 GMSL 链路反向 I2C 控制，初始化属于内核/BSP
  职责（Genio BSP 的 device-tree overlay）
- **应用层不需要感知串行器**：链路建立后就是普通 V4L2 设备，OpenCV
  `cv2.VideoCapture(dev, cv2.CAP_V4L2)` 直接打开
- 对应代码：`src/aibox_roboticdemo/perception/camera.py`（`backend="v4l2"` 分支）

## 二、代码映射（`CameraConfig` → V4L2 概念）

| 配置字段 | 默认 | V4L2 含义 / 为什么 |
|---------|------|-------------------|
| `backend` | `"mock"` | `"v4l2"` 切真机 GMSL 相机 |
| `device_id` | `0` | 设备索引**或稳定路径**。GMSL 推荐用 `/dev/v4l/by-path/...`——多相机/CSI 节点枚举时索引会漂移，路径稳定 |
| `width/height/fps` | 640×480@30 | mock 帧用；真机 1080p 改 `1920×1080@30` |
| `fourcc` | `""` | GMSL 工业相机常输出 **YUV422**，OpenCV 取帧异常时显式传 `"UYVY"`（或 `"MJPG"`）；空=沿用驱动默认 |
| `num_buffers` | `1` | **Eye-in-Hand 关键项**：臂在动，缓冲队列里的旧帧是过时画面。设 1 只留最新帧，定位/VLM 复核才有物理一致性 |
| `warmup_frames` | `10` | 打开后丢弃前 N 帧：GMSL 链路锁定 + AE/AWB 收敛前是黑帧/欠曝帧 |

真机配置示例：

```python
config.camera.backend = "v4l2"
config.camera.device_id = "/dev/v4l/by-path/platform-10800000.csi-video-index0"
config.camera.width, config.camera.height, config.camera.fps = 1920, 1080, 30
config.camera.fourcc = "UYVY"          # v4l2-ctl --list-formats-ext 确认后再定
```

时序无需改动：`tools.py` 的抓取流程本来就是「移到拍照位 → 读帧」，Eye-in-Hand
装在臂上时画面天然稳定。

## 三、真机 Bring-up 检查单（AIBOX 上电后）

```bash
# 1. 链路/驱动是否就绪（MAX96717 应出现在 I2C 与 media 拓扑中）
dmesg | grep -iE "max96717|max9296|csi|gmsl"
v4l2-ctl --list-devices
media-ctl -p                           # 看 CSI pipeline 拓扑与格式

# 2. 设备能力与像素格式（决定 fourcc 怎么配）
v4l2-ctl -d /dev/video0 --list-formats-ext

# 3. 抓一帧人工确认（画质/曝光/朝向）
v4l2-ctl -d /dev/video0 --set-fmt-video=width=1920,height=1080,pixelformat=UYVY \
         --stream-mmap --stream-count=1 --stream-to=/tmp/frame.raw
```

- 若 `/dev/video*` 不存在：Genio BSP 的 GMSL overlay 未加载（设备树/内核模块层面，
  找 BSP 侧支持）
- 若能打开但全黑：链路未锁定或镜头盖/曝光未收敛——加大 `warmup_frames` 试探

## 四、故障排查表

| 症状 | 首查 | 对应处置 |
|------|------|---------|
| `GMSL 相机打开失败` | 错误信息自带诊断（`/dev/video*` 枚举 + dmesg/v4l2-ctl 提示） | 解串器驱动未就绪 → BSP overlay |
| 打开成功但读帧全失败 | 链路锁定 | `dmesg` 看 CSI 错误；检查 FAKRA 是否插紧 |
| 画面发绿/颜色异常 | 像素格式不匹配 | `fourcc="UYVY"`（或按 `--list-formats-ext` 实际格式） |
| 运动后定位漂移 | 陈旧帧 | `num_buffers=1`（已默认）；确认未在别处缓存 frame |
| 帧率达不到标称 | 格式/带宽 | 1080p UYVY 带宽大，必要时 `"MJPG"` 或降分辨率 |

## 五、标定提醒（换相机必做）

1. **内参**（`IntrinsicsConfig`）：fx/fy/cx/cy + 畸变系数——换镜头或改分辨率后
   用棋盘格重标（`perception/calibration.py` 配套）
2. **手眼外参**（`calibration.json`）：Eye-in-Hand 的 `t_end_cam`——相机装回臂上
   后重跑手眼标定流程（`docs/可行性评估_VLM智能体.md` 第二节）
3. Windows 开发机无法测 V4L2（`_v4l2_diagnostics` 会提示用 mock）——真机联调在
   AIBOX(Ubuntu) 上进行

## 六、遗留事项

- `device_id` 真实路径/格式参数待 AIBOX + GMSL 相机到手后实测固化（本文示例为占位）
- 串行器已确认 **MAX96717 = GMSL2**；主板端解串器型号待确认，须为 GMSL2 生态
  （MAX9296A/MAX96716A/B/MAX96712，或 GMSL3 跑 GMSL2 模式）——用户态无感，
  仅 bring-up 检查单的 grep 关键字随型号调整
