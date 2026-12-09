# MobiAir — City-Scale Fine-Grained Air Quality Sensing Systems

This repository demonstrates the VOC modeling pipeline from MobiAir. The encoder learns to reconstruct masked VOC readings from 20-sample windows of VOC and speed. It then produces a 36-dimensional embedding per sample, which a supervised linear head uses to estimate the reference VOC reading.

## Run the CPU demo

The demo uses Python 3.10 and was verified with PyTorch 2.8.0 and NumPy 2.2.6 on Apple Silicon. Run these commands from the repository directory.

```sh
python -m pip install -r requirements.txt
python run_demo.py
```

The demo generates five independent synthetic CSV splits, then runs masked pretraining, embedding export, and supervised regression in sequence. Each invocation creates a new directory under `runs/`. To name the output directory yourself, pass a new path with `--run-dir`.

The original sensor datasets contain sensitive location information and must stay outside version control. Generated CSVs, model weights, embeddings, and run outputs are kept out of Git as well. Shared files should use generic, repository-relative examples for file locations.

| Output | Contents |
| --- | --- |
| `synthetic/` | Generated input CSVs with `VOC`, `Speed`, and reference `GT` |
| `pretrain.pt` | Encoder weights selected by masked validation MSE |
| `MobiAir_0.4_36_*.npy` | Fine-tuning, validation, and test embeddings |
| `regression.pt` | Linear head weights selected by validation MAE |
| `predictions.csv` | One prediction and reference value per test sample |
| `metrics.json` | Test MAE, MSE, and RMSE in synthetic data units |

## Run individual stages

Use a shared output directory across the three commands. The data directory should contain the five CSV filenames defined in `utils.py`. Each CSV needs at least 20 consecutive samples, and the supervised splits also need a numeric `GT` column.

```sh
python SSL_pretrain.py --data-dir example-csvs --run-dir runs/local --epochs 2
python embedding.py --data-dir example-csvs --run-dir runs/local
python SL_train.py --data-dir example-csvs --run-dir runs/local --epochs 25
```

Evaluation averages the overlapping window predictions for each sample, including the trailing samples, and compares those averages with the reference series. The synthetic metrics verify that the pipeline executes. Field performance requires evaluation on the original measurements.

## Third-party code

The model and data helpers in `models.py`, `utils.py`, and `config.py` include code adapted from [LIMU-BERT-Public](https://github.com/dapowan/LIMU-BERT-Public). The attention and positional encoding in `models.py` include code adapted from [UvA Deep Learning Tutorial 6](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial6/Transformers_and_MHAttention.html). The UvA tutorial credits [PyTorch Tutorials](https://docs.pytorch.org/tutorials/beginner/transformer_tutorial.html) for the positional encoding.

The original license notices for [LIMU-BERT-Public](licenses/LIMU-BERT-Public.txt), [UvA DL Notebooks](licenses/UvA-DL-Notebooks.txt), and [PyTorch Tutorials](licenses/PyTorch-Tutorials.txt) are included with this repository.
