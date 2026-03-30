"""Unit tests for QATCallback.

All tests use real torchao operations — no mocks.

Device note: the torchao bfloat16 fake-quantization kernel (used on MPS and
CUDA) requires in_features to be divisible by 128. The test model is sized
accordingly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset
from torchao.quantization import Int4WeightOnlyConfig
from torchao.quantization.qat.linear import FakeQuantizedLinear

from vs_torch_utils.callbacks import QATCallback, QATCallbackConfig

# in_features must be divisible by 128 (bfloat16 fake-quant path on MPS/CUDA)
_IN = 128
_OUT = 64
_BASE_CONFIG = Int4WeightOnlyConfig(group_size=128)


class _Model(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(_IN, _IN), nn.ReLU(), nn.Linear(_IN, _OUT))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        return F.mse_loss(self(x), y)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=1e-3)


def _trainer(**kwargs) -> Trainer:
    return Trainer(
        max_epochs=1,
        limit_train_batches=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        **kwargs,
    )


def _dataloader() -> DataLoader[tuple[torch.Tensor, ...]]:
    x = torch.randn(8, _IN)
    y = torch.randn(8, _OUT)
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _linear_modules(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, (nn.Linear, FakeQuantizedLinear))]


def test_prepare_replaces_linear_with_fake_quantized() -> None:
    config = QATCallbackConfig(base_config=_BASE_CONFIG, convert_on_fit_end=False)
    model = _Model()
    _trainer(callbacks=[QATCallback(config)]).fit(model, _dataloader())

    linears = _linear_modules(model)
    assert linears, "model has no linear layers"
    assert all(isinstance(m, FakeQuantizedLinear) for m in linears)


def test_training_runs_under_fake_quantization() -> None:
    config = QATCallbackConfig(base_config=_BASE_CONFIG, convert_on_fit_end=False)
    model = _Model()
    _trainer(callbacks=[QATCallback(config)]).fit(model, _dataloader())


def test_no_convert_keeps_fake_quantized() -> None:
    """With convert_on_fit_end=False the model stays fake-quantized after fit."""
    config = QATCallbackConfig(base_config=_BASE_CONFIG, convert_on_fit_end=False)
    model = _Model()
    _trainer(callbacks=[QATCallback(config)]).fit(model, _dataloader())

    assert all(isinstance(m, FakeQuantizedLinear) for m in _linear_modules(model))
