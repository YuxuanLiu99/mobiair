import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CONFIG_DIR, TrainConfig
from models import Net
from train import Trainer, setup_cpu
from utils import SUPERVISED_SPLITS, TimeseriesDataset, WINDOW_SIZE, embedding_path, read_features


def export_embeddings(data_dir, run_dir):
    cfg = TrainConfig.from_json(CONFIG_DIR / "pretrain.json")
    setup_cpu(cfg.seed)
    model = Net(output_embed=True)
    model.load_state_dict(torch.load(run_dir / "pretrain.pt", map_location="cpu", weights_only=True))
    trainer = Trainer(model)

    for split in SUPERVISED_SPLITS:
        windows = TimeseriesDataset(read_features(data_dir, split), seq_len=WINDOW_SIZE)
        loader = DataLoader(windows, batch_size=cfg.batch_size)
        values = trainer.predict(loader, lambda model, features: model(features))
        path = embedding_path(run_dir, split)
        np.save(path, values, allow_pickle=False)
        print(f"{split}: {values.shape} saved to {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export per-timestep MobiAir embeddings on CPU.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    export_embeddings(args.data_dir, args.run_dir)
