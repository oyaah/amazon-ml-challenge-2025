"""Loss functions and metrics for price regression."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothAbsolute(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(x * x + self.eps)


class SMAPELoss(nn.Module):
    def __init__(self, eps_denom: float = 1e-8, eps_abs: float = 1e-6) -> None:
        super().__init__()
        self.eps_denom = eps_denom
        self.smooth_abs = SmoothAbsolute(eps=eps_abs)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = predictions.float()
        targets = targets.float()
        numerator = self.smooth_abs(predictions - targets)
        denominator = (self.smooth_abs(predictions) + self.smooth_abs(targets)) * 0.5 + self.eps_denom
        return torch.mean(numerator / denominator)


class HybridLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        eps_denom: float = 1e-8,
        eps_abs: float = 1e-6,
        normalize_mse: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.eps_denom = eps_denom
        self.normalize_mse = normalize_mse
        self.smooth_abs = SmoothAbsolute(eps=eps_abs)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = predictions.float()
        targets = targets.float()

        smape_num = self.smooth_abs(predictions - targets)
        smape_den = (self.smooth_abs(predictions) + self.smooth_abs(targets)) * 0.5 + self.eps_denom
        smape = torch.mean(smape_num / smape_den)

        mse = F.mse_loss(predictions, targets, reduction="mean")
        if self.normalize_mse:
            mse = mse / (torch.mean(targets.detach() ** 2) + self.eps_denom)

        return self.alpha * smape + (1.0 - self.alpha) * mse


def calculate_smape(predictions: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-8) -> float:
    with torch.no_grad():
        numerator = torch.abs(predictions - targets)
        denominator = (torch.abs(predictions) + torch.abs(targets)) / 2.0 + epsilon
        return (torch.mean(numerator / denominator) * 100.0).item()


def get_loss_function(loss_type: str = "hybrid", **kwargs: float) -> nn.Module:
    if loss_type == "smape":
        return SMAPELoss(
            eps_denom=kwargs.get("eps_denom", 1e-8),
            eps_abs=kwargs.get("eps_abs", 1e-6),
        )
    if loss_type == "hybrid":
        return HybridLoss(
            alpha=kwargs.get("alpha", 0.7),
            eps_denom=kwargs.get("eps_denom", 1e-8),
            eps_abs=kwargs.get("eps_abs", 1e-6),
            normalize_mse=kwargs.get("normalize_mse", True),
        )
    if loss_type == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unknown loss type: {loss_type}")
