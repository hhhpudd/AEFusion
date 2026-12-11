# AEFusion: Adaptive Ellipse Fusion with Differentiable Polar-to-Cartesian Attention for Colorectal Polyp Segmentation

Official PyTorch implementation of **AEFusion**.

## Overview

AEFusion is a four-stage dual-branch CNN--Mamba network coupling **ResNet-34** and **VMamba-Tiny** via **Adaptive Ellipse Fusion (AEF)** units. At the core of each unit, **Deformable Affine Polar Attention (DAPA)** predicts an unambiguous 5-DoF elliptical coordinate frame $(c_x, c_y, a, b, \phi)$ via spatial-moment pooling, top-down center-residual refinement, strictly ordered log-aspect-ratio semi-axes, and wrap-free double-angle orientation, and performs a full differentiable 2D polar--Cartesian cycle (`EC2P -> Polar MHSA + Circular Polar Conv -> EP2C`).

## Repository Structure

```text
AEFusion/
├── formal_models.py               # AEFusion, DAPA, MSC, Gated Decoder, and geometric losses
├── formal_utils.py                # Reproducibility, moment-ellipse fitting, native-resolution metrics
├── lib/vmamba_official/           # VMamba-Tiny (VSS / SS2D) backbone implementation
├── run_formal_kvasir.py           # Kvasir-SEG single-dataset & controlled ablation runner
├── run_formal_far.py              # Patient-grouped 5-fold FAR-POLYP-SEG runner
├── run_formal_joint.py            # 5-dataset cross-center evaluation (1,305/145 leak-free split)
├── run_formal_joint_full1450.py   # 5-dataset cross-center evaluation (Standard 1,450 PraNet protocol)
├── requirements.txt
└── README.md
```

## Environment Setup

Tested on Python 3.10, PyTorch 2.1.1 (CUDA 11.8):

```bash
pip install -r requirements.txt
```

## Pretrained Backbones & Datasets

1. Place ImageNet-pretrained backbones in `./pretrained/`:
   - `resnet34-43635321.pth`
   - `vssmtiny_dp01_ckpt_epoch_292.pth`
2. Prepare public polyp segmentation benchmarks (Kvasir-SEG, CVC-ClinicDB, FAR-POLYP-SEG, CVC-ColonDB, CVC-300/EndoScene, ETIS-LaribPolypDB) under `./data/`.

## Training & Evaluation

### 1. Kvasir-SEG (Single-Dataset & Controlled Ablations)
```bash
python run_formal_kvasir.py --mode aefusion_v2 --gpu 0 --seed 2 --epochs 150
```
Supported `--mode` options: `aefusion_v2`, `v0_concat`, `v1_no_dapa`, `cafnet_ring`, `v3_dapa_circle`.

### 2. FAR-POLYP-SEG (Patient-Grouped 5-Fold Cross-Validation)
```bash
python run_formal_far.py --mode aefusion_v2 --gpu 0 --seed 2 --epochs 150
```

### 3. Five-Dataset Cross-Center Evaluation (PraNet Protocol)
- **Standard 1,450 Protocol (fixed Epoch 150)**:
  ```bash
  python run_formal_joint_full1450.py --gpu 0 --seed 2 --epochs 150
  ```
- **Strict Leak-Free 1,305/145 Split (`split_seed=20261001`)**:
  ```bash
  python run_formal_joint.py --mode aefusion_v2 --gpu 0 --seed 0 --epochs 150
  ```

## Acknowledgements

This codebase builds upon [VMamba](https://github.com/MzeroMiko/VMamba), [FAFuse](https://github.com/EchoSixHIYA/FAFuse), and [CAFNet](https://github.com/EchoSixHIYA/CAFNet).
