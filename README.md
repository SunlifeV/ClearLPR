# ClearLPR

English | [简体中文](README_CN.md)

Chinese license plate recognition (OCR) training, evaluation, and ONNX export code supporting **CCPD** (`CCPD2019`, `CCPD2020/ccpd_green`) and **[CBLPRD-330k](https://github.com/SunlifeV/CBLPRD-330k)**.

Under the constraint of direct NPU deployment, this repo focuses on three problems:
1. Extreme regional/province imbalance in raw plate datasets (e.g. CCPD is mostly `皖` plates).
2. Avoiding manual two-row splitting and crop errors on double-layer plates by recognizing single-layer and double-layer plates end to end.
3. Providing ready-to-use training, evaluation, and ONNX export code for `CBLPRD-330k`.

**For production deployment, fine-tuning or joint training with your own domain data is recommended**; if you need higher accuracy on `CCPD2019` hard scenes, increase the model width and training epochs.

![Plate OCR Overview](assets/overview.png)

## Overview

- Single-layer and double-layer plates share one 2D spatial attention network (8 slots), with a training-only auxiliary CTC branch removed at export.
- Default model: `1.152M` params, `399.2M` MACs (`64 x 160`), standard ops only; `export.py` fuses `Conv+BN` and outputs `N x 8 x C`.
- Training mixes `bbox` crops with 4-point perspective warps, with pixel-level degradations on GPU.
- Handles province imbalance via two-stage training, resampling, logit adjustment, and `Province-Suffix CutMix`, with grouped evaluation by scene, plate type, and province.
- Supports `cache.py` disk caching (with change validation) and `train.py --resume` checkpoint recovery.

## Results

Do not judge by `ccpd_base`'s `99.86%` alone: since roughly 96% of `CCPD2019` is `皖` plates, overall accuracy hides weak generalization to other provinces. At the same `99.86%`, training on CCPD alone only reaches `90.4%` province-averaged recall (`ProvRec`) and `0.9515` balanced accuracy (`BalAcc`, combining province and group accuracy). Adding `CBLPRD-330k` keeps `ccpd_base` at `99.86%` while raising `ProvRec` to `99.7%` (worst province `98.9%`), `BalAcc` to `0.9965`, and `non_wan_acc` to `99.64%`, covering all 31 provinces and 7 plate types (`99.5%` avg on `CBLPRD`).

### Validation (`ccpd_base` & `CBLPRD-330k`)

| Config | `ccpd_base` (99,996) | `CBLPRD` Avg | `ProvRec` (Avg) | `BalAcc` | `non_wan_acc` | Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `configs/ccpd.yaml` | 99.86% (99,854/99,996) | — | 90.4% | 0.9515 | 98.97% | [ccpd_spatial_auxctc](runs/ccpd_spatial_auxctc_20261217-222454) |
| `configs/ccpd_cblprd.yaml` | 99.86% (99,855/99,996) | 99.5% | 99.7% (worst 98.9%) | 0.9965 | 99.64% | [ccpd_cblprd_spatial_auxctc](runs/ccpd_cblprd_spatial_auxctc_20261217-222454) |

Each run folder above contains `weights/best.pt` and `weights/best.onnx` for direct use with `eval.py`, `export.py`, and `infer.py`.

Per-type accuracy of `configs/ccpd_cblprd.yaml` on `CBLPRD-330k` val: `普通蓝牌` 100.0% (3,900/3,900), `新能源小型车` 100.0% (4,051/4,052), `黑色车牌` 99.9% (1,336/1,337), `新能源大型车` 99.8% (2,601/2,606), `拖拉机绿牌` 99.5% (1,325/1,332), `单层黄牌` 99.5% (2,552/2,565), `双层黄牌` 98.0% (1,287/1,313).

Metrics:
- `ProvRec`: unweighted average of first-character accuracy across provinces (each province counts equally so `皖` does not dominate).
- `BalAcc`: balanced accuracy, `0.5 * (ProvRec + unweighted mean plate accuracy across scenes/plate types)`.
- `non_wan_acc`: full-plate accuracy on all non-`皖` plates.

### CCPD2019 Hard Scenes (`bbox`)

| Config | `blur` (20,611) | `challenge` (50,003) | `db` (10,132) | `fn` (20,967) | `rotate` (10,053) | `tilt` (30,216) | `weather` (9,999) | 7-Scene Avg (151,981) | `splits/test.txt` 6-Scene (141,982) | `ProvRec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `configs/ccpd.yaml` | 83.85% | 87.93% | 75.45% | 82.61% | 90.46% | 78.47% | 98.41% | 84.79% | 83.83% | 75.3% |
| `configs/ccpd_cblprd.yaml` | 80.67% | 86.36% | 75.35% | 82.02% | 90.52% | 77.87% | 98.43% | 83.63% | 82.59% | 85.2% |

## Install

```bash
pip install -r requirements.txt
```

## Datasets

Use the original dataset directory layout directly (no pre-cropping or label conversion needed; see [CBLPRD-330k](https://github.com/SunlifeV/CBLPRD-330k)). Default configs look for `datasets/` under the repository root.

```text
datasets/
├── CCPD2019/
│   ├── ccpd_base/
│   ├── ccpd_blur/
│   ├── ccpd_db/
│   ├── ccpd_fn/
│   ├── ccpd_rotate/
│   ├── ccpd_tilt/
│   ├── ccpd_weather/
│   ├── ccpd_challenge/
│   └── splits/
│       ├── train.txt
│       └── val.txt
├── CCPD2020/
│   └── ccpd_green/
│       ├── train/
│       └── val/
└── CBLPRD-330k/
    ├── train.txt
    └── val.txt
```

Edit `data.train_sources` and `data.val_sources` in [configs/ccpd.yaml](configs/ccpd.yaml) or [configs/ccpd_cblprd.yaml](configs/ccpd_cblprd.yaml):

- **CCPD2019** (official split files):
  ```yaml
  train_sources:
    - type: ccpd
      root: datasets/CCPD2019
      ann_file: splits/train.txt
  val_sources:
    - type: ccpd
      root: datasets/CCPD2019
      ann_file: splits/val.txt
  ```
- **CCPD2019 multi-scene validation** (add scene folders to `val_sources` to report accuracy per scene):
  ```yaml
  val_sources:
    - type: ccpd
      root: datasets/CCPD2019
      ann_file: splits/val.txt
    - type: ccpd
      root: datasets/CCPD2019/ccpd_blur
    - type: ccpd
      root: datasets/CCPD2019/ccpd_db
    - type: ccpd
      root: datasets/CCPD2019/ccpd_fn
    - type: ccpd
      root: datasets/CCPD2019/ccpd_rotate
    - type: ccpd
      root: datasets/CCPD2019/ccpd_tilt
    - type: ccpd
      root: datasets/CCPD2019/ccpd_weather
    - type: ccpd
      root: datasets/CCPD2019/ccpd_challenge
  ```
- **CCPD2020 (`ccpd_green`)**: omit `ann_file` to scan a folder recursively (`ccpd_np` images without 7-field filenames are skipped automatically).

## Disk Cache (Optional, Recommended)

Disk caching is not mandatory: by default `train.py` and `eval.py` read raw images directly and only log a hint if no cache is present. Reading hundreds of thousands of raw images directly is slow, so running `cache.py` to pack plate crops under `data.cache_dir` (default `cache/`) is recommended. Make sure you have enough free disk space first (~`2.6 GB` for `CCPD`, ~`3.9 GB` for `CCPD + CBLPRD-330k`):

```bash
# Build train/val cache for CCPD
python cache.py configs/ccpd.yaml

# Build train/val cache for CCPD + CBLPRD-330k
python cache.py configs/ccpd_cblprd.yaml

# Force rebuild
python cache.py configs/ccpd_cblprd.yaml --force
```

The cache checks the image list and crop settings on load; if you add/remove images or change crop settings, training raises an error until you rerun `python cache.py` (or delete the old cache file).

## Usage

Run commands from the repository root:

```bash
# Train on CCPD
python train.py configs/ccpd.yaml

# Train on CCPD + CBLPRD-330k
python train.py configs/ccpd_cblprd.yaml

# Resume from last checkpoint
python train.py configs/ccpd_cblprd.yaml --resume runs/<exp>/weights/last.pt

# Fine-tune from pretrained weights
python train.py configs/ccpd_cblprd.yaml --pretrained runs/<exp>/weights/best.pt

# Distill from a teacher checkpoint
python train.py configs/ccpd_cblprd.yaml \
  --teacher-config configs/ccpd_cblprd.yaml \
  --teacher-weights runs/<teacher>/weights/best.pt

# Evaluate (optionally sweep post-hoc logit adjustment tau)
python eval.py --config configs/ccpd_cblprd.yaml --weights runs/<exp>/weights/best.pt --posthoc-tau 0.0 0.2 0.4

# Export ONNX (auto-loads runs/<exp>/config.yaml, outputs runs/<exp>/weights/best.onnx by default)
python export.py --weights runs/<exp>/weights/best.pt

# Run ONNX inference on an image or directory (no PyTorch dependency)
python infer.py --onnx runs/<exp>/weights/best.onnx --image <image_or_dir>

# Visualize spatial attention heatmap on plate images
python visualize.py --config configs/ccpd_cblprd.yaml --weights runs/<exp>/weights/best.pt --image <image_or_dir> --output slots.png
```

## Outputs

Each training run writes to `runs/<experiment>_<timestamp>/`:

- `config.yaml` — config snapshot used for the run
- `train.log` — cache status, per-epoch metrics, and final grouped report
- `metrics.csv` — per-epoch metrics (`lr_start`, `lr_end`, `train_loss`, `plate_acc`, `char_acc`, `province_macro_recall`, `balanced_acc`, `worst_group_acc`, `wan_acc`, `non_wan_acc`, etc.)
- `final_report.txt` — evaluation on `weights/best.pt` grouped by CCPD scene, CBLPRD plate type, and province
- `weights/best.pt` — EMA model weights for evaluation and export
- `weights/last.pt` — full checkpoint for `--resume`

## Structure

```text
ClearLPR/
├── assets/         # overview.png
├── configs/
│   ├── ccpd.yaml
│   └── ccpd_cblprd.yaml
├── data/           # parsers.py, augment.py, cache.py, dataset.py
├── models/         # blocks.py, recognizer.py, losses.py
├── runs/           # pretrained weights (best.pt / best.onnx) and logs
├── tools/          # config.py, vocab.py, seed.py, ema.py, checkpoint.py, logger.py, training_utils.py
├── cache.py
├── evaluator.py
├── train.py
├── eval.py
├── export.py
├── infer.py
├── visualize.py
└── requirements.txt
```

## Citation

If you use this repository or the `CBLPRD-330k` dataset in your work, please cite:

```bibtex
@misc{clearlpr,
  author = {S L},
  title = {ClearLPR},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/SunlifeV/ClearLPR}},
}

@misc{china-balanced-license-plate-recognition-dataset-330k,
  author = {S L},
  title = {China-Balanced-License-Plate-Recognition-Dataset-330k},
  year = {2023},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/SunlifeV/CBLPRD-330k}},
}
```
