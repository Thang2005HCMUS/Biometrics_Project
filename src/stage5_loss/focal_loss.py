from abc import ABC, abstractmethod
from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module, ABC):
    """Stage 5 (Abstract): Khuôn mẫu hàm mất mát Binary Focal Loss.

    Input:
        logits (torch.Tensor): Dự đoán từ Stage 4, shape `(B, 1)` (Train: `(34, 1)`).
        targets (torch.Tensor): Nhãn làm mượt từ Stage 3, shape `(B, 1)` (`0.05` hoặc `0.95`).
    Output:
        torch.Tensor: Scalar loss 0 chiều, shape `()`, dtype `torch.float32`.
    """

    @abstractmethod
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ...


class DefaultBinaryFocalLoss(BinaryFocalLoss):
    """Stage 5 (Default Mock): Trả về scalar tensor `()` có giữ graph để test `backward()`."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (logits - targets).pow(2).mean() * 0.0 + torch.tensor(
            0.5, device=logits.device, dtype=torch.float32
        )


class BinaryFocalLossImpl(BinaryFocalLoss):
    """Stage 5 (Implementation): Binary Focal Loss khớp công thức `train.py` của tác giả Nes2Net.

    Tham chiếu:
    - https://github.com/Liu-Tianchi/Nes2Net/blob/main/train.py (Apache-2.0 License).
    - `focal_loss = alpha * (1 - pt) ** gamma * bce_loss`, với `pt = exp(-bce_loss)`.
    """

    SUPPORTED_REDUCTIONS = ("mean", "sum", "none")

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        use_logits: bool = True,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma phải >= 0.0, nhận {gamma}.")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha phải nằm trong (0.0, 1.0], nhận {alpha}.")
        if reduction not in self.SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"reduction phải thuộc {self.SUPPORTED_REDUCTIONS}, nhận {reduction!r}."
            )

        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.use_logits = bool(use_logits)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits và targets phải cùng shape, nhận logits={tuple(logits.shape)} "
                f"vs targets={tuple(targets.shape)}."
            )
        targets_cast = targets.to(device=logits.device, dtype=logits.dtype)
        if self.use_logits:
            bce_loss = F.binary_cross_entropy_with_logits(
                logits, targets_cast, reduction="none"
            )
        else:
            bce_loss = F.binary_cross_entropy(logits, targets_cast, reduction="none")

        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1.0 - pt) ** self.gamma * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def create_loss(kind: str = "default", **kwargs) -> BinaryFocalLoss:
    """Factory tạo instance cho Stage 5 (`BinaryFocalLoss`)."""
    registry = {
        "default": DefaultBinaryFocalLoss,
        "binary_focal": BinaryFocalLossImpl,
        "focal": BinaryFocalLossImpl,
    }
    if kind not in registry:
        raise ValueError(f"Unknown BinaryFocalLoss kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
