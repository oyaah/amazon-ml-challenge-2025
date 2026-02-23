"""Training script for Smart Product Pricing challenge."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from embedding_extractor import EmbeddingExtractor
from model import PricePredictor


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(os.path.join(Config.DATASET_FOLDER, "train.csv"))
    test_df = pd.read_csv(os.path.join(Config.DATASET_FOLDER, "test.csv"))
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    return train_df, test_df


def extract_or_load_embeddings(df: pd.DataFrame, split_name: str) -> np.ndarray:
    cache_path = os.path.join(Config.EMBEDDINGS_FOLDER, f"{split_name}_embeddings.npy")
    if os.path.exists(cache_path):
        print(f"Loading cached {split_name} embeddings from {cache_path}")
        return np.load(cache_path)

    extractor = EmbeddingExtractor(model_id=Config.LLAVA_MODEL_ID, use_stage_b=Config.USE_TWO_STAGE_PREPROCESSING)
    embeddings = extractor.process_dataset(
        texts=df["catalog_content"].fillna("").tolist(),
        image_urls=df["image_link"].fillna("").tolist(),
        batch_size=Config.LLAVA_BATCH_SIZE,
        num_download_workers=Config.NUM_DOWNLOAD_WORKERS,
        stage_b_batch_size=Config.STAGE_B_BATCH_SIZE,
    )

    os.makedirs(Config.EMBEDDINGS_FOLDER, exist_ok=True)
    np.save(cache_path, embeddings)
    return embeddings


def train() -> float:
    train_df, test_df = load_data()

    train_embeddings = extract_or_load_embeddings(train_df, "train")
    test_embeddings = extract_or_load_embeddings(test_df, "test")

    prices = train_df["price"].values
    prices_transformed = np.log(prices + Config.LOG_OFFSET) if Config.USE_LOG_PRICE else prices

    X_train, X_val, y_train, y_val = train_test_split(
        train_embeddings,
        prices_transformed,
        test_size=Config.VAL_SPLIT,
        random_state=42,
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    predictor = PricePredictor(
        hidden_dims=Config.MLP_HIDDEN_DIMS,
        dropout_rate=Config.DROPOUT_RATE,
        learning_rate=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
        loss_type=Config.LOSS_TYPE,
        loss_alpha=Config.LOSS_ALPHA,
        use_log_price=Config.USE_LOG_PRICE,
        log_offset=Config.LOG_OFFSET,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        predictor.optimizer,
        T_0=10,
        T_mult=2,
    )

    best_val_smape = float("inf")
    patience_counter = 0

    for epoch in range(Config.MAX_EPOCHS):
        train_metrics = predictor.train_epoch(train_loader)
        val_metrics = predictor.evaluate(val_loader)
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{Config.MAX_EPOCHS} | "
            f"Train Loss: {train_metrics['loss']:.4f} | Train SMAPE: {train_metrics['smape']:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val SMAPE: {val_metrics['smape']:.2f}%"
        )

        if val_metrics["smape"] < best_val_smape - Config.MIN_DELTA:
            best_val_smape = val_metrics["smape"]
            patience_counter = 0
            os.makedirs(Config.CHECKPOINT_FOLDER, exist_ok=True)
            torch.save(predictor.model.state_dict(), os.path.join(Config.CHECKPOINT_FOLDER, "best_model.pt"))
            print(f"  New best model saved (SMAPE: {best_val_smape:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= Config.PATIENCE:
                print(f"Early stopping after {epoch + 1} epochs")
                break

    predictor.model.load_state_dict(torch.load(os.path.join(Config.CHECKPOINT_FOLDER, "best_model.pt")))
    predictions = predictor.predict(test_embeddings)

    submission = pd.DataFrame({"id": test_df["id"], "price": predictions})
    submission.to_csv("test_out.csv", index=False)
    print("Saved submission to test_out.csv")

    return best_val_smape


if __name__ == "__main__":
    train()
