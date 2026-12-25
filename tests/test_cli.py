"""CLI 后端覆盖参数测试（run --vlm/--asr/--detector 与 --simulate 优先级）."""

from aibox_roboticdemo.main import _prepare_run_config, parse_args


def test_cli_overrides_apply():
    """显式覆盖参数生效（start_all.ps1 传真实后端的路径）."""
    args = parse_args(["run", "--vlm", "openai", "--asr", "funasr", "--detector", "mock"])
    config = _prepare_run_config(args)
    assert config.vlm.backend == "openai"
    assert config.asr.backend == "funasr"
    assert config.inference.backend == "mock"
    assert config.vlm.base_url == "http://127.0.0.1:8000/v1"  # 默认地址不变


def test_cli_no_flags_keep_defaults():
    """不带覆盖参数 = 配置默认（零依赖 mock 语义不变）."""
    config = _prepare_run_config(parse_args(["run"]))
    assert config.vlm.backend == "mock"
    assert config.asr.backend == "mock"
    assert config.inference.backend == "rfdetr_seg"


def test_simulate_forces_mock_over_cli_flags():
    """--simulate 语义最强：压过任何显式覆盖（强制全 mock）."""
    config = _prepare_run_config(parse_args(["run", "--simulate", "--vlm", "openai"]))
    assert config.vlm.backend == "mock"
    assert config.inference.backend == "mock"
    assert config.camera.backend == "mock"
    assert config.arm.protocol == "mock"
