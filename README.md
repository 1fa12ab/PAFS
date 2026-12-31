# PAFS

Official PyTorch implementation of:

**Generative Client-Side Gradient Leakage Attack via Poisoning-Driven Analytical Feature Separation in Federated Learning**

*IEEE Internet of Things Journal*, 2026.

[Paper](https://doi.org/10.1109/JIOT.2026.3730897)

## Overview

PAFS is a generative client-side gradient leakage framework for federated learning. It integrates poisoning-driven analytical feature separation with hierarchical feature fidelity (HFF) to investigate privacy leakage in federated learning systems.

This repository accompanies our paper and provides research implementations, experimental configurations, and evaluation utilities.

## Repository Structure

```text
PAFS/
├── configs/              # Experimental configurations
├── data/                 # Dataset preparation
├── scripts/              # Experiment scripts
├── src/pafs/             # Core implementation
├── tests/                # Unit tests
├── requirements.txt
├── pyproject.toml
└── RESEARCH_USE_ONLY.md
```

## Environment

- Python 3.10
- PyTorch
- Torchvision
- CUDA-compatible GPU recommended

Additional dependencies are listed in `requirements.txt`.

## Datasets

The experiments cover two benchmark datasets:

- **CIFAR-100**
- **ImageNet (ILSVRC 2012)**

All images are resized to 224 × 224 pixels and scaled to [0, 1].

ImageNet is not distributed with this repository and must be obtained separately.

## Experimental Configurations

| Configuration | Description |
|---|---|
| `cifar100_demo.yaml` | Lightweight demonstration |
| `cifar100_paper.yaml` | CIFAR-100 experimental settings |
| `imagenet_paper.yaml` | ImageNet experimental settings |
| `generator_hff_imagenet.yaml` | HFF generator training settings |

The lightweight demo is intended for functionality verification. Its results should not be directly compared with the quantitative results reported in the paper.

For detailed experimental settings and methodology, please refer to the original paper.

## HFF Generator

The HFF implementation follows the hierarchical feature weighting scheme described in Eq. (23), using per-stage mean squared errors.

The main experiments use a stratified 20% subset of ImageNet as the auxiliary dataset.

The original experiments use pretrained initialization from reference [21]. Random initialization is also supported, although the resulting performance may differ from the reported results.

## Pretrained Models

The final generator checkpoints will be released separately.

| Dataset | Checkpoint | Availability |
|---|---|---|
| CIFAR-100 | `generator_cifar100.pth` | Coming soon |
| ImageNet | `generator_imagenet.pth` | Coming soon |

## Reproducibility

The experimental configurations are provided to facilitate academic reproducibility. Full end-to-end verification of the refactored implementation remains pending.

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{wu2026pafs,
  author  = {Wu, Liwen and Xin, Yubo and Zhou, Kaixiang and
             Gong, Haixiao and Nie, Yuqi and Yao, Shaowen and
             He, Jie and Xu, Caixu and Lv, Xingguo and
             Gao, Zhan and Yang, Jiewen},
  title   = {Generative Client-Side Gradient Leakage Attack
             via Poisoning-Driven Analytical Feature Separation
             in Federated Learning},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  doi     = {10.1109/JIOT.2026.3730897}
}
```

## Research Use Only

This repository is provided exclusively for academic research and privacy auditing in controlled environments.

Please refer to [RESEARCH_USE_ONLY.md](RESEARCH_USE_ONLY.md) for additional information.
