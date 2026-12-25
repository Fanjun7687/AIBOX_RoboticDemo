"""程序入口：aibox-demo 命令.

子命令：
    run        启动智能体（默认）：--command 单指令；无 --command 进入交互 REPL
    detect     单帧检测自检（拍照位 -> 检测打印）
    calibrate  手眼标定向导（模拟模式生成默认标定文件）
通用：
    --simulate 全链路模拟（无需硬件）；--debug 调试日志；-V 版本
"""

from __future__ import annotations

import argparse
import logging
import sys

from aibox_roboticdemo import __version__
from aibox_roboticdemo.config.settings import AppConfig
from aibox_roboticdemo.core.exceptions import AIBOXError
from aibox_roboticdemo.utils.logger import setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数."""
    parser = argparse.ArgumentParser(
        prog="aibox-demo", description="AIBOX 机器人演示程序（VLM+Harness 智能体）"
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    # 全局参数组：主命令与子命令均可识别（SUPPRESS 避免子命令默认值覆盖）
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="开启 DEBUG 级别日志")
    common.add_argument(
        "--simulate", action="store_true", default=argparse.SUPPRESS,
        help="全链路模拟（无需相机/机械臂硬件）",
    )

    sub = parser.add_subparsers(dest="command_name")

    run_p = sub.add_parser("run", parents=[common], help="启动智能体（默认子命令）")
    run_p.add_argument("--command", type=str, default=None, help="单条指令执行后退出")
    run_p.add_argument(
        "--vlm", choices=("mock", "openai", "cli"), default=None,
        help="覆盖 VLM 后端（真实服务用 openai，如 start_all.ps1 拉起后）",
    )
    run_p.add_argument("--vlm-url", dest="vlm_url", default=None, help="覆盖 VLM 服务地址")
    run_p.add_argument(
        "--asr", choices=("mock", "funasr"), default=None,
        help="覆盖 ASR 后端（REPL voice 用真实转写需 funasr）",
    )
    run_p.add_argument(
        "--detector", choices=("rfdetr_seg", "onnx", "mock", "ccs1"), default=None,
        help="覆盖推理后端（RF-DETR 微调前 demo 建议 mock）",
    )

    sub.add_parser("detect", parents=[common], help="单帧检测自检")

    cal_p = sub.add_parser("calibrate", parents=[common], help="手眼标定向导")
    cal_p.add_argument("--samples", type=int, default=12, help="标定位姿数（建议 10~20）")

    args = parser.parse_args(argv)
    if args.command_name is None:
        args.command_name = "run"
        args.command = None
    if not hasattr(args, "debug"):
        args.debug = False
    if not hasattr(args, "simulate"):
        args.simulate = False
    return args


def _make_config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig()
    config.debug = bool(getattr(args, "debug", False))
    config.simulate = bool(getattr(args, "simulate", False))
    return config


def _apply_backend_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    """CLI 显式后端覆盖（优先级高于配置默认；start_all.ps1 在服务就绪后传真实后端）."""
    if getattr(args, "vlm", None):
        config.vlm.backend = args.vlm
    if getattr(args, "vlm_url", None):
        config.vlm.base_url = args.vlm_url
    if getattr(args, "asr", None):
        config.asr.backend = args.asr
    if getattr(args, "detector", None):
        config.inference.backend = args.detector


def _prepare_run_config(args: argparse.Namespace) -> AppConfig:
    """run 子命令的配置装配：CLI 覆盖 → --simulate 强制全 mock（语义最强，压过覆盖）."""
    config = _make_config(args)
    _apply_backend_overrides(config, args)
    if config.simulate:
        # 模拟模式强制全链路 mock（相机/推理/VLM/机械臂）
        config.camera.backend = "mock"
        config.inference.backend = "mock"
        config.vlm.backend = "mock"
        config.arm.protocol = "mock"
    return config


def _cmd_run(args: argparse.Namespace) -> None:
    from aibox_roboticdemo.core.app import Application

    Application(_prepare_run_config(args)).run(command=args.command)


def _cmd_detect(args: argparse.Namespace) -> None:
    """检测自检：模拟帧 -> 配置后端推理（默认 RF-DETR-Seg，可验证真实模型）."""
    from aibox_roboticdemo.core.app import build_context

    config = _make_config(args)
    config.camera.backend = "mock"  # 自检用模拟帧（相机硬件链路随 run 验证）
    if config.simulate:
        config.inference.backend = "mock"
    # 非 simulate 时尊重配置后端（默认 rfdetr_seg，需 models/ 下有模型文件）
    ctx = build_context(config)  # build_context 内部已完成 backend.load()
    ctx.camera.open()
    frame = ctx.camera.read()
    assert frame is not None
    for det in ctx.detector.detect(frame):
        locate = det.locate_px()
        axis = det.grasp_axis_deg()
        axis_txt = f" 朝向={axis:.0f}°" if axis is not None else ""
        print(
            f"  {det.name}: score={det.score:.2f} 定位={locate}{axis_txt} "
            f"bbox=({det.x1:.0f},{det.y1:.0f},{det.x2:.0f},{det.y2:.0f}) "
            f"mask={'√' if det.mask is not None else '×'}"
        )
    ctx.camera.close()


def _cmd_calibrate(args: argparse.Namespace) -> None:
    """标定向导：模拟模式生成默认标定文件；真机流程打印操作指引."""
    from pathlib import Path

    from aibox_roboticdemo.perception.calibration import HandEyeCalibration
    from aibox_roboticdemo.utils.geometry import make_transform

    config = _make_config(args)
    out = Path(config.calibration_file)
    if config.simulate or config.arm.protocol == "mock":
        # 模拟默认手眼：相机与末端同向（单位旋转），工具朝下即视线向下
        calib = HandEyeCalibration(
            t_end_cam=make_transform().tolist(),
            table_z=config.table_z,
            n_samples=0,
            method="MOCK",
        )
        out.write_text(calib.to_json(), encoding="utf-8")
        print(f"模拟标定文件已生成: {out.resolve()}")
        return
    print(
        "真机标定流程（详见 docs/可行性评估_VLM智能体.md 第二节）：\n"
        "  1. 标定内参：棋盘格 10~20 张不同角度照片 -> cv2.calibrateCamera\n"
        "  2. 固定标定板于桌面；机械臂以位置式指令走 N 个差异位姿，每处拍照\n"
        "  3. 用 HandEyeCalibrator.add_sample(指令位姿FK, 图像) 逐个添加\n"
        f"  4. calibrate() -> 保存到 {out.resolve()}\n"
        "  （向导式采集脚本将在机械臂型号定型后补充）"
    )


def main(argv: list[str] | None = None) -> None:
    """CLI 主函数（AIBOXError 统一转为友好错误信息，退出码 1）."""
    args = parse_args(argv)
    setup_logging(level=logging.DEBUG if args.debug else logging.INFO)
    try:
        if args.command_name == "detect":
            _cmd_detect(args)
        elif args.command_name == "calibrate":
            _cmd_calibrate(args)
        else:
            _cmd_run(args)
    except AIBOXError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        if not args.debug:
            print("（--debug 查看完整日志）", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
