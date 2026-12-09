# MobiAir: Unleashing Sensor Mobility for City-scale and Fine-grained Air-Quality Monitoring with AirBERT

MobiAir uses vehicle-mounted sensors and AirBERT to estimate pollutant concentrations for city-scale, fine-grained air quality monitoring. The published evaluation covers volatile organic compounds (VOC), particulate matter (PM₂.₅ and PM₁₀), nitrogen dioxide (NO₂), sulfur dioxide (SO₂), carbon monoxide (CO), and ozone (O₃). [MobiSys 2024 paper](https://doi.org/10.1145/3643832.3661872)

The runnable example in this repository demonstrates VOC estimation with synthetic data. The encoder learns to reconstruct masked VOC readings from 20-sample windows of VOC and speed. It then produces a 36-dimensional embedding per sample, which a supervised linear head uses to estimate the reference VOC reading.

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

## Citation

If you use MobiAir in your research, please cite the [MobiSys 2024 paper](https://doi.org/10.1145/3643832.3661872).

```bibtex
@inproceedings{liu2024mobiair,
  author    = {Liu, Yuxuan and Wang, Haoyang and Man, Fanhang and
               Xu, Jingao and Dang, Fan and Liu, Yunhao and
               Zhang, Xiao-Ping and Chen, Xinlei},
  title     = {{MobiAir}: Unleashing Sensor Mobility for City-scale and Fine-grained Air-Quality Monitoring with {AirBERT}},
  booktitle = {Proceedings of the 22nd Annual International Conference on Mobile Systems, Applications and Services},
  series    = {MobiSys '24},
  year      = {2024},
  pages     = {223--236},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3643832.3661872},
  url       = {https://doi.org/10.1145/3643832.3661872}
}
```

## License

The original code in this repository is licensed under the [MIT License](LICENSE) by Yuxuan Liu. Third-party code is covered by the license notices in the relevant source files.
