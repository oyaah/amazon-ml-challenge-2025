"""MLP model and predictor wrapper for price regression."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from losses import calculate_smape, get_loss_function


class MLPRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int = 4096,
        hidden_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.3,
        loss_type: str = "hybrid",
        loss_alpha: float = 0.7,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [2048, 1024, 512, 256, 128]

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate)])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)
        self.criterion = get_loss_function(loss_type, alpha=loss_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(predictions, targets)


class PricePredictor:
    def __init__(
        self,
        hidden_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.3,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        loss_type: str = "hybrid",
        loss_alpha: float = 0.7,
        use_log_price: bool = True,
        log_offset: float = 1.0,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_log_price = use_log_price
        self.log_offset = log_offset

        self.model = MLPRegressor(
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate,
            loss_type=loss_type,
            loss_alpha=loss_alpha,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    def transform_price(self, price: np.ndarray) -> np.ndarray:
        return np.log(price + self.log_offset) if self.use_log_price else price

    def inverse_transform_price(self, log_price: np.ndarray) -> np.ndarray:
        return np.exp(log_price) - self.log_offset if self.use_log_price else log_price

    def train_epoch(self, train_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds: List[float] = []
        all_targets: List[float] = []

        for embeddings, prices in train_loader:
            embeddings = embeddings.to(self.device)
            prices = prices.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(embeddings)
            loss = self.model.compute_loss(predictions, prices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            all_preds.extend(predictions.detach().cpu().numpy())
            all_targets.extend(prices.detach().cpu().numpy())

        preds_original = self.inverse_transform_price(np.array(all_preds))
        targets_original = self.inverse_transform_price(np.array(all_targets))
        smape = calculate_smape(torch.tensor(preds_original), torch.tensor(targets_original))

        return {"loss": total_loss / len(train_loader), "smape": smape}

    def evaluate(self, val_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds: List[float] = []
        all_targets: List[float] = []

        with torch.no_grad():
            for embeddings, prices in val_loader:
                embeddings = embeddings.to(self.device)
                prices = prices.to(self.device)
                predictions = self.model(embeddings)
                loss = self.model.compute_loss(predictions, prices)
                total_loss += loss.item()
                all_preds.extend(predictions.cpu().numpy())
                all_targets.extend(prices.cpu().numpy())

        preds_original = self.inverse_transform_price(np.array(all_preds))
        targets_original = self.inverse_transform_price(np.array(all_targets))
        smape = calculate_smape(torch.tensor(preds_original), torch.tensor(targets_original))

        return {"loss": total_loss / len(val_loader), "smape": smape}

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.tensor(embeddings, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_log = self.model(x).cpu().numpy()
        y = self.inverse_transform_price(y_log)
        return np.maximum(y, 0.01)
