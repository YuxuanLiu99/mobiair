import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, TensorDataset

from config import CONFIG_DIR, RegressionModelConfig, TrainConfig, read_json
from models import fetch_regression
from train import Trainer, setup_cpu
from utils import EMBEDDING_SIZE, TimeseriesDataset, WINDOW_SIZE, embedding_path, read_series


def apply_model(model, batch):
    features, _ = batch
    return model(features)


def batch_loss(model, batch):
    _, targets = batch
    return mse_loss(apply_model(model, batch), targets)


def average_overlapping_windows(predictions):
    window_count, window_size = predictions.shape
    point_count = window_count + window_size - 1
    sums = np.zeros(point_count)
    counts = np.zeros(point_count, dtype=int)
    for offset in range(window_size):
        sums[offset:offset + window_count] += predictions[:, offset]
        counts[offset:offset + window_count] += 1
    return sums / counts


def train_regression(data_dir, run_dir, epochs):
    cfg = TrainConfig.from_json(CONFIG_DIR / "train.json")
    model_cfg = RegressionModelConfig.from_json(read_json(CONFIG_DIR / "regression.json")["gru_v1"])
    setup_cpu(cfg.seed)

    def make_split(split):
        gt = read_series(data_dir, split, ("GT",))
        windows = TimeseriesDataset(gt, seq_len=WINDOW_SIZE)
        values = np.load(embedding_path(run_dir, split), allow_pickle=False)
        expected = (len(windows), WINDOW_SIZE, EMBEDDING_SIZE)
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"{split}: expected finite embeddings with shape {expected}, got {values.shape}")
        target_windows = np.stack([windows[i] for i in range(len(windows))])
        tensors = torch.from_numpy(values.astype(np.float32, copy=False)), torch.from_numpy(target_windows)
        return DataLoader(TensorDataset(*tensors), batch_size=cfg.batch_size), gt[:, 0]

    train_loader, _ = make_split("finetune")
    validation_loader, validation_gt = make_split("val")
    test_loader, test_gt = make_split("test")
    model = fetch_regression("gru", model_cfg, input=EMBEDDING_SIZE, output=1)
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=cfg.lr))

    def predict_series(loader):
        return average_overlapping_windows(trainer.predict(loader, apply_model).squeeze(-1))

    def validation_mae():
        return np.abs(predict_series(validation_loader) - validation_gt).mean()

    trainer.fit(train_loader, epochs, batch_loss, validation_mae, run_dir / "regression.pt")
    predictions = predict_series(test_loader)
    errors = predictions - test_gt
    mse = float(np.square(errors).mean())
    metrics = {
        "test_points": len(test_gt),
        "mae": float(np.abs(errors).mean()),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }
    result = json.dumps(metrics, indent=2, allow_nan=False)
    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_index", "prediction", "GT"))
        writer.writerows(zip(range(len(test_gt)), predictions, test_gt))
    (run_dir / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit and assess the MobiAir linear regression head on CPU.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    train_regression(args.data_dir, args.run_dir, args.epochs)
