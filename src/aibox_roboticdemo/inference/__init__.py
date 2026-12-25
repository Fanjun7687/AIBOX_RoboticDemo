"""推理模块：可插拔推理后端（rfdetr_seg / onnx / mock / ccs1）.

双模型方案：默认 RF-DETR-Seg（实例分割，掩码定位），YOLO 保留随时切回；
二者共用 InferenceBackend 接口，业务零改动（评估见 docs/双模型推理方案）。
"""

from aibox_roboticdemo.config.settings import InferenceConfig
from aibox_roboticdemo.core.exceptions import AIBOXError
from aibox_roboticdemo.inference.base import InferenceBackend, MockBackend, RawDetection


def create_backend(config: InferenceConfig) -> InferenceBackend:
    """按配置创建推理后端（业务代码只面向 InferenceBackend 接口）."""
    backend: InferenceBackend
    if config.backend == "mock":
        backend = MockBackend()
    elif config.backend == "rfdetr_seg":
        from aibox_roboticdemo.inference.rfdetr_backend import RFDetrSegBackend

        backend = RFDetrSegBackend(
            model_path=config.model_path,
            labels=config.labels,
            input_size=config.input_size,
            conf_threshold=config.conf_threshold,
            mask_threshold=config.mask_threshold,
            background_class_id=config.background_class_id,
        )
    elif config.backend == "onnx":
        from aibox_roboticdemo.inference.onnx_backend import OnnxRuntimeBackend

        backend = OnnxRuntimeBackend(
            model_path=config.model_path,
            labels=config.labels,
            input_size=config.input_size,
            conf_threshold=config.conf_threshold,
        )
    elif config.backend == "ccs1":
        from aibox_roboticdemo.inference.ccs1_backend import Ccs1Backend

        backend = Ccs1Backend(model_path=config.model_path, labels=config.labels)
    else:
        raise AIBOXError(f"未知推理后端: {config.backend}")
    return backend


__all__ = [
    "InferenceBackend",
    "MockBackend",
    "RawDetection",
    "create_backend",
]
