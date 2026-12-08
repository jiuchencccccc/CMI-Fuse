# CMI-Fuse: Counterfactual Message Intervention for Infrared and Visible Image Fusion

PyTorch implementation of **CMI-Fuse** (*Counterfactual Message Intervention for Infrared and Visible Image Fusion*).

## Overview

CMI-Fuse regulates cross-modal message passing according to downstream reconstruction utility rather than feature compatibility alone:

1. **Simplex-Augmented Directed Message Graph**: Multi-scale dilated context tokens exchange directed intra- and cross-modal messages ($30$ candidate routes per decoder stage, $90$ routes across three stages) equipped with an explicit zero-valued null sink at every target node.
2. **Counterfactual Policy Learning**: Surgical single-edge deletions $\operatorname{do}(m_e = 0)$ quantify exact route-level risk shifts during policy training, supervising a compact $17{,}023$-parameter ($0.22\%$) tri-factor utility and degradation-aware policy on top of the frozen fusion backbone ($7{,}888{,}387$ parameters total).
3. **Simplex-Preserving Null-Route Intervention**: At inference, a selective harmfulness gate attenuates predicted counterproductive routes and redirects the removed routing mass directly into the target null sink in a single forward pass, conserving the routing simplex while keeping benign peer weights invariant.

## Repository Structure

```text
CMI-Fuse/
├── src/cmi_fuse/
│   ├── model.py              # Encoders, simplex-augmented message router, and CMI-Fuse decoder
│   ├── losses.py             # Self-calibrated intensity, Sobel gradient, and SSIM fusion risk
│   ├── conditions.py         # Asymmetric sensor-degradation synthesis for policy training
│   ├── data.py               # Paired IR/VIS dataset loader and deterministic train/val split
│   ├── color.py              # RGB <-> YCbCr luminance conversion
│   ├── backbone_training.py  # Stage 1: Multi-scale backbone training
│   ├── policy_training.py    # Stage 2: Counterfactual deletion policy optimization
│   └── inference.py          # Single-pass paired IR/VIS image fusion
├── scripts/
│   ├── train_backbone.py
│   ├── train_policy.py
│   └── infer.py
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ and PyTorch 2.0+ are required.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Data Preparation

Organize registered infrared and visible training/test pairs with matching filenames:

```text
DATA_ROOT/
├── train/
│   ├── ir/    # Single-channel infrared images
│   └── vi/    # RGB visible images
└── test/
    ├── ir/
    └── vi/
```

Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`.

## Training and Inference

### 1. Train the Multi-Scale Backbone (Stage 1)

```bash
python scripts/train_backbone.py \
  --dataset-root DATA_ROOT \
  --save-dir runs/backbone \
  --epochs 20 --batch-size 2 --crop-size 256 \
  --seed 3407 --device cuda:0
```

### 2. Train the Counterfactual Policy (Stage 2)

```bash
python scripts/train_policy.py \
  --checkpoint runs/backbone/best.pt \
  --dataset-root DATA_ROOT \
  --save-dir runs/cmi_fuse \
  --epochs 6 --batch-size 2 --crop-size 256 \
  --max-train-samples 512 --max-val-samples 16 \
  --intervention-strength 0.05 \
  --seed 3407 --device cuda:0
```

### 3. Fuse Test Image Pairs

```bash
python scripts/infer.py \
  --checkpoint runs/cmi_fuse/best.pt \
  --ir-dir DATA_ROOT/test/ir \
  --vis-dir DATA_ROOT/test/vi \
  --output-dir results/cmi_fuse \
  --intervention-strength 0.05 \
  --device cuda:0
```

## Unit Tests

```bash
python -m unittest discover -s tests -v
```
