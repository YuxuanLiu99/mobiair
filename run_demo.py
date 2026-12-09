import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from utils import SPLIT_FILES


PROJECT_DIR = Path(__file__).resolve().parent
ROW_COUNTS = {"pretrain": 192, "pretrain_val": 64, "finetune": 96, "val": 64, "test": 64}


def generate_synthetic_data(data_dir):
    data_dir.mkdir()
    rng = np.random.default_rng(3431)
    for split, filename in SPLIT_FILES.items():
        rows = ROW_COUNTS[split]
        t = np.arange(rows) / 12 + rng.uniform(0, 2 * np.pi)
        speed = 12 + 4 * np.cos(t / 2) + rng.normal(0, 0.3, rows)
        reference = 18 + 5 * np.sin(t) + rng.normal(0, 0.4, rows)
        voc = 1.3 * reference + 0.25 * speed + rng.normal(0, 0.8, rows)
        with (data_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("VOC", "Speed", "GT"))
            writer.writerows(zip(voc.round(5), speed.round(5), reference.round(5)))


def run_demo(run_dir):
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    data_dir = run_dir / "synthetic"
    generate_synthetic_data(data_dir)
    for script, title in (
        ("SSL_pretrain.py", "Masked pretraining"),
        ("embedding.py", "Embedding export"),
        ("SL_train.py", "Supervised regression"),
    ):
        print(f"\n{title}", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(PROJECT_DIR / script), "--data-dir", str(data_dir), "--run-dir", str(run_dir)],
            check=True,
        )
    print("\nSynthetic demo completed. See metrics.json and predictions.csv in the output directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the MobiAir pipeline on generated synthetic data.")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    run_demo(args.run_dir or PROJECT_DIR / "runs" / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f"))
