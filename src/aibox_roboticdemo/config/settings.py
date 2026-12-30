"""全局配置定义（数据类，后续可扩展为从 yaml/toml 加载）.

单位约定：距离 mm，角度 deg（与 utils/geometry 一致）。
默认值即「模拟模式」可用配置，真机部署按硬件实际修改。
"""

from dataclasses import dataclass, field


@dataclass(slots=True)
class SerialConfig:
    """串口配置."""

    port: str = "COM3"  # AIBOX(Ubuntu) 上通常为 /dev/ttyUSB0 或 /dev/ttyAMA*
    baudrate: int = 115200
    timeout: float = 1.0


@dataclass(slots=True)
class CameraConfig:
    """相机配置（Eye-in-Hand，FAKRA/GMSL 链路：相机端 MAX96717 串行器）.

    backend="v4l2"（真机 GMSL 相机，用户态为标准 V4L2 设备）时：
    - device_id 推荐稳定路径 /dev/v4l/by-path/...（设备索引在多相机时会漂移）
    - fourcc 传 "UYVY"/"MJPG"（GMSL 工业相机常输出 YUV422）；空串=不干预
    - num_buffers=1 仅缓存最新帧（Eye-in-Hand 臂在动，陈旧帧有害）
    - warmup_frames 打开后丢弃的前 N 帧（GMSL 链路锁定 + AE/AWB 收敛）
    """

    backend: str = "mock"  # mock | v4l2
    device_id: str | int = 0  # V4L2 设备索引或稳定路径（GMSL 推荐路径）
    width: int = 640  # mock 帧分辨率；真机 1080p 改 1920x1080
    height: int = 480
    fps: int = 30
    fourcc: str = ""  # 例 "UYVY"/"MJPG"；空=不设置（沿用驱动默认）
    num_buffers: int = 1  # V4L2 缓冲数（1=最低延迟/最新帧）
    warmup_frames: int = 10  # 打开后丢弃的预热帧数


@dataclass(slots=True)
class IntrinsicsConfig:
    """相机内参（模拟默认值；真机用标定结果替换）.

    pinhole 模型：pixel_to_ray: x=(u-cx)/fx, y=(v-cy)/fy
    """

    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    dist_coeffs: list[float] = field(default_factory=list)  # k1,k2,p1,p2,k3...


@dataclass(slots=True)
class KinematicsConfig:
    """运动学配置.

    mock 模式使用 CartesianKinematics（关节向量即 [x,y,z] 目标，mm）；
    真机定型后在此扩展 DH 参数或厂商 IK 配置。
    """

    kind: str = "cartesian"  # cartesian（模拟）| vendor（待真机接入）


@dataclass(slots=True)
class ArmConfig:
    """机械臂配置（功能边界：串口位置式指令 + 夹爪角回读）."""

    protocol: str = "mock"  # mock | generic（真机厂商协议占位）
    joint_limits: list[list[float]] = field(
        default_factory=lambda: [
            [-500.0, 500.0],
            [-500.0, 500.0],
            [0.0, 400.0],
        ]
    )
    max_speed: float = 100.0  # mm/s（模拟）；真机为 deg/s
    observe_pose: list[float] = field(default_factory=lambda: [300.0, 0.0, 350.0])
    grasp_height: float = 30.0  # 抓取时末端相对桌面的下降高度（物高假设）
    approach_height: float = 80.0  # 进退安全高度（相对桌面）


@dataclass(slots=True)
class GripperConfig:
    """夹爪配置（角度可回读 → 抓取双信号判定）."""

    open_angle: float = 90.0
    closed_angle: float = 10.0
    # 判定「夹住物体」：闭合指令后实际角 >= closed_angle + margin（未完全闭合）
    hold_margin: float = 12.0


@dataclass(slots=True)
class SafetyConfig:
    """Harness 安全校验配置（fail-closed）."""

    workspace_min: list[float] = field(default_factory=lambda: [-50.0, -300.0, 0.0])
    workspace_max: list[float] = field(default_factory=lambda: [500.0, 300.0, 450.0])
    max_step: float = 400.0  # 相邻路径点最大直线距离 mm（模拟放宽；真机按速度×周期计算）


@dataclass(slots=True)
class InferenceConfig:
    """推理后端配置（双模型可插拔：rfdetr_seg / onnx / mock / ccs1）.

    默认 rfdetr_seg（RF-DETR-Seg 实例分割，掩码质心定位 + PCA 抓取朝向）；
    切回 YOLO 只需 backend="onnx"（YOLOv8/11 导出的 ONNX）。
    模型文件缺失时 load() 前置报错（fail-closed），模拟模式强制 mock。
    """

    backend: str = "rfdetr_seg"
    model_path: str = "models/rfdetr_seg_nano.onnx"
    labels: list[str] = field(default_factory=lambda: ["红色方块", "蓝色方块", "绿色方块", "原木方块", "盒子"])
    input_size: int = 312  # RF-DETR-Seg Nano 官方分辨率 312x312（Small=384/Medium=432）
    conf_threshold: float = 0.25
    mask_threshold: float = 0.5  # 掩码二值化阈值（仅分割后端使用）
    # 背景槽位（见 rfdetr_backend 模块 docstring）：
    #   -1 = 微调模型（连续 0-based 类别 ID，Roboflow 常规，最后一槽为背景）
    #   None = 官方 COCO 预训练权重（稀疏 ID，全部槽位为前景）
    background_class_id: int | None = -1


@dataclass(slots=True)
class VLMConfig:
    """VLM 配置（Qwen3-VL，Genio 官方包）.

    backend:
    - mock:   离线开发/测试，规则化返回
    - openai: OpenAI 兼容 HTTP 服务（如 vLLM serve）
    - cli:    封装 Genio 官方 vlm_cmdline_tool 进程调用
    """

    backend: str = "mock"
    model: str = "qwen3vl-2b"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = ""
    cli_cmd: str = "mllm_llava"
    cli_config: str = ""  # 官方包 config yaml 路径
    timeout: float = 30.0


@dataclass(slots=True)
class AsrConfig:
    """ASR 语音指令配置（Fun-ASR-Nano-2512，本地 FunASR 服务）.

    backend:
    - mock:   离线开发/测试，返回固定指令（管道验证，单变量纪律）
    - funasr: 本地 FunASR HTTP 服务（scripts/serve_fun_asr.py）
    """

    backend: str = "mock"
    base_url: str = "http://127.0.0.1:8001"
    model: str = "Fun-ASR-Nano-2512"
    sample_rate: int = 16000  # 麦克风采集采样率（FunASR 模型输入要求 16k）
    device: int | None = None  # 麦克风输入设备索引（None=系统默认；排查时按诊断输出指定）
    max_seconds: float = 10.0  # 单轮录音上限（防失控长录音）
    vad_rms_threshold: float = 300.0  # 语音帧 RMS 阈值（能量 VAD，按环境标定）
    vad_tail_ms: float = 800.0  # 语音后连续静音多久判定说完
    timeout: float = 30.0  # ASR 服务调用超时


@dataclass(slots=True)
class AppConfig:
    """应用总配置."""

    name: str = "AIBOX RoboticDemo"
    debug: bool = False
    simulate: bool = False  # True: 全链路模拟（无需任何硬件）
    table_z: float = 10.0  # 桌面平面高度（base 系，标定副产物/默认值）
    calibration_file: str = "calibration.json"  # 手眼标定结果文件
    camera: CameraConfig = field(default_factory=CameraConfig)
    intrinsics: IntrinsicsConfig = field(default_factory=IntrinsicsConfig)
    serial: SerialConfig = field(default_factory=SerialConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
