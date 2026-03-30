"""QAT vs Baseline MNIST comparison.

Trains a deterministic MLP on MNIST with and without QAT, then prints a
comparison report of accuracy, training time, and model size.

Usage:
    uv run python examples/qat_mnist.py

Device notes:
  - MPS / CUDA: the torchao bfloat16 fake-quant kernel requires
    in_features % 128 == 0. The model pads MNIST's 784 inputs to 896.
  - CUDA only: set convert_on_fit_end=True to get actual int4 weights and
    real size/speed gains (requires the mslk CUDA extension).
"""

import io
import time
from dataclasses import dataclass

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule, Trainer
from torch.utils.data import DataLoader, Subset
from torchao.quantization import Int4WeightOnlyConfig
from torchmetrics.classification import MulticlassAccuracy
from torchvision import transforms
from torchvision.datasets import MNIST

from vs_torch_utils.callbacks import QATCallback, QATCallbackConfig

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

# MNIST input is 784; pad to 896 (= 7 × 128) so all in_features are
# divisible by 128, as required by the bfloat16 fake-quant path on MPS/CUDA.
_PADDED_INPUT = 896


class MNISTModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(_PADDED_INPUT, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        self.val_acc = MulticlassAccuracy(num_classes=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = F.pad(x, (0, _PADDED_INPUT - x.size(1)))
        return self.net(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        return F.cross_entropy(self(x), y)

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int) -> None:
        x, y = batch
        self.val_acc.update(self(x), y)

    def on_validation_epoch_end(self) -> None:
        self.log("val_acc", self.val_acc.compute(), prog_bar=False)
        self.val_acc.reset()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01, momentum=0.9)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

_DL = DataLoader[tuple[torch.Tensor, ...]]


def mnist_dataloaders(
    train_size: int = 2000,
    val_size: int = 500,
    batch_size: int = 64,
) -> tuple[_DL, _DL]:
    train_ds = Subset(
        MNIST("~/.cache/mnist", train=True, download=True, transform=_TRANSFORM),
        range(train_size),
    )
    val_ds = Subset(
        MNIST("~/.cache/mnist", train=False, download=True, transform=_TRANSFORM),
        range(val_size),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, num_workers=0),
        DataLoader(val_ds, batch_size=batch_size, num_workers=0),
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class Result:
    label: str
    accuracy: float
    train_seconds: float
    size_bytes: int


def _model_size_bytes(model: LightningModule) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def train(
    label: str,
    callbacks: list,
    train_dl: _DL,
    val_dl: _DL,
    max_epochs: int = 3,
    limit_train_batches: int = 50,
    limit_val_batches: int = 20,
) -> Result:
    L.seed_everything(42, workers=True)
    model = MNISTModel()
    trainer = Trainer(
        max_epochs=max_epochs,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        deterministic=True,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=callbacks,
    )
    t0 = time.perf_counter()
    trainer.fit(model, train_dl, val_dl)
    elapsed = time.perf_counter() - t0
    return Result(
        label=label,
        accuracy=float(trainer.logged_metrics["val_acc"]),
        train_seconds=elapsed,
        size_bytes=_model_size_bytes(model),
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_report(baseline: Result, qat: Result) -> None:
    acc_diff = qat.accuracy - baseline.accuracy
    time_diff = qat.train_seconds - baseline.train_seconds
    size_diff_pct = (qat.size_bytes - baseline.size_bytes) / baseline.size_bytes

    cuda_available = torch.cuda.is_available()
    size_note = f"{size_diff_pct:>+9.1%}" if cuda_available else "     (*)"

    w = 50
    print()
    print("╔" + "═" * w + "╗")
    print(f"║{'QAT vs Baseline — MNIST':^{w}}║")
    print("╠" + "═" * w + "╣")
    print(f"║  {'Metric':<16}{'Baseline':>12}{'QAT':>12}{'Delta':>6}  ║")
    print("╠" + "─" * w + "╣")
    print(f"║  {'Accuracy':<16}{baseline.accuracy:>11.2%}{qat.accuracy:>11.2%}{acc_diff:>+7.2%}  ║")
    print(
        f"║  {'Train time':<16}{baseline.train_seconds:>10.2f}s{qat.train_seconds:>10.2f}s"
        f"{time_diff:>+6.2f}s  ║"
    )
    print(
        f"║  {'Model size':<16}{baseline.size_bytes / 1e6:>10.2f}M"
        f"{qat.size_bytes / 1e6:>10.2f}M{size_note}  ║"
    )
    if not cuda_available:
        print("╠" + "─" * w + "╣")
        print(f"║  {'(*) Real size/speed gains require convert step':^{w - 2}}  ║")
        print(f"║  {'(CUDA + mslk). Set convert_on_fit_end=True on GPU.':^{w - 2}}  ║")
    print("╚" + "═" * w + "╝")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    train_dl, val_dl = mnist_dataloaders()

    baseline = train("Baseline", callbacks=[], train_dl=train_dl, val_dl=val_dl)

    # convert_on_fit_end=True produces real int4 weights but requires the mslk
    # CUDA extension — it does not work on MPS (Apple Silicon). Set to True
    # only when running on a CUDA device with mslk installed.
    qat_config = QATCallbackConfig(
        base_config=Int4WeightOnlyConfig(group_size=128),
        convert_on_fit_end=False,
    )
    qat = train("QAT", callbacks=[QATCallback(qat_config)], train_dl=train_dl, val_dl=val_dl)

    print_report(baseline, qat)


if __name__ == "__main__":
    main()
