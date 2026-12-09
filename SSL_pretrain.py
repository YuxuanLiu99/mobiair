import argparse
from pathlib import Path

import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader

from config import CONFIG_DIR, MaskConfig, TrainConfig
from models import Net
from train import Trainer, setup_cpu
from utils import LIBERTDataset4Pretrain, Preprocess4Mask, TimeseriesDataset, WINDOW_SIZE, read_features


def masked_loss(model, batch):
    features, positions, targets = batch
    return mse_loss(model(features, positions).squeeze(-1), targets)


def pretrain(data_dir, run_dir, epochs):
    cfg = TrainConfig.from_json(CONFIG_DIR / "pretrain.json")
    mask = MaskConfig.from_json(CONFIG_DIR / "mask.json")
    setup_cpu(cfg.seed)

    def make_loader(split):
        windows = TimeseriesDataset(read_features(data_dir, split), seq_len=WINDOW_SIZE)
        dataset = LIBERTDataset4Pretrain(windows, pipeline=[Preprocess4Mask(mask)])
        return DataLoader(dataset, batch_size=cfg.batch_size)

    train_loader = make_loader("pretrain")
    validation_loader = make_loader("pretrain_val")
    model = Net()
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=cfg.lr))

    def validation_loss():
        total = sum(masked_loss(model, batch).item() * len(batch[0]) for batch in validation_loader)
        return total / len(validation_loader.dataset)

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "pretrain.pt"
    trainer.fit(train_loader, epochs, masked_loss, validation_loss, checkpoint)
    print(f"Saved encoder weights as {checkpoint.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain the MobiAir masked VOC encoder on CPU.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    pretrain(args.data_dir, args.run_dir, args.epochs)
