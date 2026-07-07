# RMU-Net

PyTorch implementation of **RMU-Net** (Residual Mobile U-Net) for **brain tumor segmentation** from multi-modal MRI, based on:

> Saeed, M.U.; Ali, G.; Bin, W.; et al. **RMU-Net: A Novel Residual Mobile U-Net Model for Brain Tumor Segmentation from MR Images.** *Electronics* 2021, 10, 1962.  
> https://doi.org/10.3390/electronics10161962

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

RMU-Net combines:
- **MobileNetV2** encoder (lightweight, depthwise separable convolutions)
- **Residual blocks** in the encoder for deeper feature learning
- **U-Net decoder** with skip connections and deep supervision

Evaluated on **BraTS 2018/2019/2020** for three tumor sub-regions:
- **WT** — Whole Tumor
- **TC** — Tumor Core
- **ET** — Enhancing Tumor

## Architecture

```
Input (4 modalities, 224×224)
        │
        ▼
┌───────────────────────────────┐
│  MobileNetV2 Encoder          │
│  + Residual Blocks            │
│  (multi-scale skip features)  │
└───────────────────────────────┘
        │
        ▼
┌───────────────────────────────┐
│  U-Net Decoder                │
│  (upsample + skip concat)     │
│  + deep supervision head      │
└───────────────────────────────┘
        │
        ▼
Segmentation map (4 classes)
```

## Project structure

```
.
├── rmu_net/
│   ├── models/rmu_net.py      # RMU-Net architecture
│   ├── data/dataset.py        # BraTS loader + synthetic demo data
│   ├── data/transforms.py     # Normalization & augmentation
│   ├── metrics.py             # Dice, Jaccard, sensitivity, specificity
│   ├── train.py               # Training loop
│   └── config.py
├── train.py                   # Training CLI
├── evaluate.py                # Evaluation CLI
├── predict.py                 # Inference on NIfTI volumes
├── docs/PAPER.md              # Paper summary & dataset layout
├── tests/
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/usman548/RMU-Net.git
cd RMU-Net

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

## Quick start (demo — no BraTS download needed)

```bash
python train.py --demo --device cpu
python evaluate.py --checkpoint checkpoints/rmu_net_best.pt --device cpu
```

This trains for 2 epochs on **synthetic MRI slices** to verify the pipeline.

## Train on BraTS

1. Download BraTS data from the [Synapse portal](https://www.synapse.org/#!Synapse:syn25829067/wiki/610118).

2. Organize as:

```
data/BraTS2020/Training/
  BraTS20_Training_001/
    *_flair.nii.gz
    *_t1.nii.gz
    *_t1ce.nii.gz
    *_t2.nii.gz
    *_seg.nii.gz
```

3. Train with paper hyperparameters:

```bash
python train.py \
  --data-dir data/BraTS2020/Training \
  --epochs 200 \
  --batch-size 16 \
  --lr 0.0001 \
  --device cuda
```

### Training settings (from paper)

| Parameter | Value |
|-----------|-------|
| Input size | 224 × 224 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 16 |
| Max epochs | 200 |
| Early stopping | 10 epochs |
| LR reduction | ×0.4 after 5 epochs without improvement |
| Loss | Cross-entropy |
| Augmentation | Flip, rotation, scale + crop |

## Evaluation

```bash
python evaluate.py --checkpoint checkpoints/rmu_net_best.pt --data-dir data/BraTS2020/Training
```

Metrics reported: **Dice**, **Jaccard**, **Sensitivity**, **Specificity** for ET, WT, TC.

## Inference

```bash
python predict.py \
  --checkpoint checkpoints/rmu_net_best.pt \
  --flair path/to/flair.nii.gz \
  --t1 path/to/t1.nii.gz \
  --t1ce path/to/t1ce.nii.gz \
  --t2 path/to/t2.nii.gz \
  --output-dir outputs/predictions
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Expected performance (paper, with augmentation)

| Dataset | WT | TC | ET |
|---------|-----|-----|-----|
| BraTS 2020 | 91.35% | 88.13% | 83.26% |
| BraTS 2019 | 91.76% | 91.23% | 83.19% |
| BraTS 2018 | 90.80% | 86.75% | 79.36% |

> Reproducing exact paper scores requires full BraTS training with the complete preprocessing pipeline and sufficient compute (GPU recommended).

## Disclaimer

This is a research implementation for educational purposes. **Not for clinical use.**

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{saeed2021rmunet,
  title={RMU-Net: A Novel Residual Mobile U-Net Model for Brain Tumor Segmentation from MR Images},
  author={Saeed, Muhammad Usman and Ali, Ghulam and Bin, Wang and others},
  journal={Electronics},
  volume={10},
  number={16},
  pages={1962},
  year={2021},
  publisher={MDPI},
  doi={10.3390/electronics10161962}
}
```

## License

MIT — see [LICENSE](LICENSE).
