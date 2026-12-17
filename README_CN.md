# ClearLPR

[English](README.md) | 简体中文

中文车牌识别（OCR）训练、评估与 ONNX 导出代码，支持 **CCPD**（`CCPD2019`、`CCPD2020/ccpd_green`）和 **[CBLPRD-330k](https://github.com/SunlifeV/CBLPRD-330k)**。

本项目在保证 NPU 可直接部署的前提下，主要解决三个问题：
1. 原始车牌数据受地域影响导致的极端省份长尾分布（如 CCPD 绝大部分为 `皖` 牌）；
2. 常规模型识别双层车牌需要先切分上下行、容易引入裁剪误差，这里用单双层端到端直接识别替代；
3. 提供 `CBLPRD-330k` 数据集的配套训练、评估与 ONNX 导出代码。

**实际部署建议结合自身业务场景数据进行微调或联合训练**；如需进一步提升 `CCPD2019` 困难场景分数，可适当增大模型通道数与训练轮数。

![Plate OCR 原理与注意力效果图](assets/overview.png)

## 说明

- 单双层车牌共用同一网络（2D 空间注意力，8 槽位）直接输出字符，训练期附带辅助 CTC，导出时移除。
- 默认配置 `1.152M` 参数、`399.2M` MACs（`64 x 160`），仅含常规算子，`export.py` 融合 `Conv+BN` 后输出 `N x 8 x C`。
- 训练混合 `bbox` 裁剪与四点透视矫正，像素级退化增强在 GPU 上执行。
- 针对长尾省份提供两阶段训练、重采样、Logit Adjustment 与 `Province-Suffix CutMix`，评估按场景、车牌类型与省份分组输出。
- 支持 `cache.py` 磁盘缓存（自动校验变更）与 `train.py --resume` 断点续训。

## 实测分数

评估验证集表现不应仅看 `ccpd_base` 的 `99.86%`：`CCPD2019` 中约 96% 为 `皖` 牌，总体准确率容易掩盖外省样本的识别短板。在 `ccpd_base` 同为 `99.86%` 的情况下，仅使用 CCPD 训练时，各省平均识别率（`ProvRec`）仅为 `90.4%`，综合衡量各省与各类别表现的均衡准确率（`BalAcc`）仅为 `0.9515`；引入 `CBLPRD-330k` 联合训练后，`ccpd_base` 保持 `99.86%`，`ProvRec` 提升至 `99.7%`（最差省份 `98.9%`），`BalAcc` 提升至 `0.9965`，`non_wan_acc` 提升至 `99.64%`，同时覆盖全国 31 个省份与 7 类车牌（`CBLPRD` 各类平均 `99.5%`）。

### 验证集（`ccpd_base` & `CBLPRD-330k`）

| 配置 | `ccpd_base` (99,996) | `CBLPRD` 各类平均 | 各省平均 (`ProvRec`) | `BalAcc` | `non_wan_acc` | 权重目录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `configs/ccpd.yaml` | 99.86% (99,854/99,996) | — | 90.4% | 0.9515 | 98.97% | [ccpd_spatial_auxctc](runs/ccpd_spatial_auxctc_20261217-222454) |
| `configs/ccpd_cblprd.yaml` | 99.86% (99,855/99,996) | 99.5% | 99.7% (最差省 98.9%) | 0.9965 | 99.64% | [ccpd_cblprd_spatial_auxctc](runs/ccpd_cblprd_spatial_auxctc_20261217-222454) |

以上两个权重目录内均包含 `weights/best.pt` 与 `weights/best.onnx`，可直接用于 `eval.py`、`export.py` 与 `infer.py`。

`configs/ccpd_cblprd.yaml` 在 `CBLPRD-330k` 验证集各车牌类型准确率：`普通蓝牌` 100.0% (3,900/3,900)、`新能源小型车` 100.0% (4,051/4,052)、`黑色车牌` 99.9% (1,336/1,337)、`新能源大型车` 99.8% (2,601/2,606)、`拖拉机绿牌` 99.5% (1,325/1,332)、`单层黄牌` 99.5% (2,552/2,565)、`双层黄牌` 98.0% (1,287/1,313)。

指标说明：
- `ProvRec`：各省份首位汉字识别率的算术平均（每个省权重相同，避免被占绝大多数的 `皖` 牌掩盖）。
- `BalAcc`：均衡准确率，`0.5 * (ProvRec + 各场景/各车牌类型平均整牌准确率)`，同时反映不同省份和不同车牌类型的整体表现。
- `non_wan_acc`：所有非 `皖` 字头车牌的整牌准确率。

### CCPD2019 困难场景（`bbox`）

| 配置 | `blur` (20,611) | `challenge` (50,003) | `db` (10,132) | `fn` (20,967) | `rotate` (10,053) | `tilt` (30,216) | `weather` (9,999) | 7 场景总分 (151,981) | `splits/test.txt` 6 场景 (141,982) | `ProvRec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `configs/ccpd.yaml` | 83.85% | 87.93% | 75.45% | 82.61% | 90.46% | 78.47% | 98.41% | 84.79% | 83.83% | 75.3% |
| `configs/ccpd_cblprd.yaml` | 80.67% | 86.36% | 75.35% | 82.02% | 90.52% | 77.87% | 98.43% | 83.63% | 82.59% | 85.2% |

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集准备

直接使用官方原版目录结构，不需要提前切图或转换标注格式（[CBLPRD-330k 下载](https://github.com/SunlifeV/CBLPRD-330k)）。默认配置读取项目根目录下的 `datasets/`：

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

在 [configs/ccpd.yaml](configs/ccpd.yaml) 或 [configs/ccpd_cblprd.yaml](configs/ccpd_cblprd.yaml) 中修改 `data.train_sources` 和 `data.val_sources`：

- **CCPD2019**（使用官方 split 列表）：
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
- **CCPD2019 多场景验证**（在 `val_sources` 中追加场景子目录，训练结束会按场景打印准确率）：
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
- **CCPD2020（`ccpd_green`）**：不填 `ann_file` 即可递归扫描目录（非 7 段文件名的 `ccpd_np` 会自动跳过）。

## 磁盘缓存（可选，推荐）

磁盘缓存并非强制开启：`train.py` 与 `eval.py` 默认直接读取原图，未检测到缓存时仅输出提示信息。由于直接随机读取数十万张图像会产生较高的磁盘 IO 开销、显著影响训练速度，建议预先运行 `cache.py` 将车牌区域打包至 `data.cache_dir`（默认 `cache/`）。构建前请确认磁盘具备充足剩余空间（`CCPD` 约 `2.6 GB`，`CCPD + CBLPRD-330k` 约 `3.9 GB`）：

```bash
# 为 CCPD 构建 train/val 缓存
python cache.py configs/ccpd.yaml

# 为 CCPD + CBLPRD-330k 构建 train/val 缓存
python cache.py configs/ccpd_cblprd.yaml

# 强制重建
python cache.py configs/ccpd_cblprd.yaml --force
```

加载缓存时会校验图像列表与裁剪参数；若增删图像或修改相关配置，程序将直接报错，重新执行 `python cache.py`（或删除旧缓存文件）即可。

## 使用方法

在项目根目录下执行：

```bash
# 仅使用 CCPD 训练
python train.py configs/ccpd.yaml

# 使用 CCPD + CBLPRD-330k 训练
python train.py configs/ccpd_cblprd.yaml

# 从断点恢复训练
python train.py configs/ccpd_cblprd.yaml --resume runs/<exp>/weights/last.pt

# 从预训练权重微调
python train.py configs/ccpd_cblprd.yaml --pretrained runs/<exp>/weights/best.pt

# 使用教师模型蒸馏
python train.py configs/ccpd_cblprd.yaml \
  --teacher-config configs/ccpd_cblprd.yaml \
  --teacher-weights runs/<teacher>/weights/best.pt

# 评估（可选扫描后验 logit adjustment 参数 tau）
python eval.py --config configs/ccpd_cblprd.yaml --weights runs/<exp>/weights/best.pt --posthoc-tau 0.0 0.2 0.4

# 导出 ONNX（自动读取 runs/<exp>/config.yaml，默认导出到权重同目录 runs/<exp>/weights/best.onnx）
python export.py --weights runs/<exp>/weights/best.pt

# 使用 ONNXRuntime 推理单张图片或目录（不依赖 PyTorch）
python infer.py --onnx runs/<exp>/weights/best.onnx --image <图片或目录>

# 可视化空间注意力热图
python visualize.py --config configs/ccpd_cblprd.yaml --weights runs/<exp>/weights/best.pt --image <图片或目录> --output slots.png
```

## 训练输出

每次训练保存在 `runs/<experiment>_<timestamp>/`：

- `config.yaml`：本次训练使用的配置快照
- `train.log`：缓存状态、每轮指标以及最终分组评估报告
- `metrics.csv`：每轮指标（`lr_start`、`lr_end`、`train_loss`、`plate_acc`、`char_acc`、`province_macro_recall`、`balanced_acc`、`worst_group_acc`、`wan_acc`、`non_wan_acc` 等）
- `final_report.txt`：`weights/best.pt` 按 CCPD 场景、CBLPRD 车牌类型及省份统计的评估结果
- `weights/best.pt`：EMA 权重，用于评估与导出
- `weights/last.pt`：完整断点权重，用于 `--resume`

## 目录结构

```text
ClearLPR/
├── assets/         # overview.png
├── configs/
│   ├── ccpd.yaml
│   └── ccpd_cblprd.yaml
├── data/           # parsers.py, augment.py, cache.py, dataset.py
├── models/         # blocks.py, recognizer.py, losses.py
├── runs/           # 预训练权重（best.pt / best.onnx）与训练日志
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

## 引用

如果在研究或项目中使用了本仓库或 `CBLPRD-330k` 数据集，欢迎引用：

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
