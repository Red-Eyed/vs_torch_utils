from lightning import Trainer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.core import LightningModule
from pydantic import BaseModel, ConfigDict
from torchao.core.config import AOBaseConfig
from torchao.quantization import quantize_
from torchao.quantization.qat import QATConfig, QATStep


class QATCallbackConfig(BaseModel):
    """Configuration for :class:`QATCallback`.

    Args:
        base_config: A torchao PTQ config, e.g.
            ``Int4WeightOnlyConfig(group_size=32)`` or
            ``Int8DynamicActivationInt4WeightConfig()``.
        convert_on_fit_end: If ``True`` (default), convert fake-quantized
            weights to real quantized weights after ``trainer.fit()`` ends.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    base_config: AOBaseConfig
    convert_on_fit_end: bool = True


class QATCallback(Callback):
    """Quantization-Aware Training (QAT) callback using torchao.

    Applies fake quantization to the model at the start of training and
    converts to actual quantization at the end. Uses the torchao QAT API:
    https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/

    Example::

        from torchao.quantization import Int4WeightOnlyConfig
        from vs_torch_utils.callbacks import QATCallback, QATCallbackConfig

        config = QATCallbackConfig(base_config=Int4WeightOnlyConfig(group_size=32))
        trainer = Trainer(callbacks=[QATCallback(config)])
        trainer.fit(model)
    """

    def __init__(self, config: QATCallbackConfig) -> None:
        super().__init__()
        self.config = config

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        quantize_(pl_module, QATConfig(self.config.base_config, step=QATStep.PREPARE))

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.config.convert_on_fit_end:
            quantize_(pl_module, QATConfig(self.config.base_config, step=QATStep.CONVERT))
