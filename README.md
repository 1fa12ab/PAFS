# PAFS

This repository contains a cleaned demo implementation and configuration files for the paper:

**Generative Client-Side Gradient Leakage Attack via Poisoning-Driven Analytical Feature Separation in Federated Learning**

## Status

The code is currently being organized for reproducibility. This initial release provides a sanitized, modular demo version of the pipeline and small-scale configuration files. Full experimental scripts and large-scale settings will be gradually released.

## What is included

- FedSGD-style federated training with a frozen ResNet-50 feature extractor.
- Training of a malicious model excluding the target class.
- Poisoning-stage update generation under three aggregation modes:
  - `none`
  - `multikrum`
  - `fang`
- HFF-guided generator training.
- Analytical FC-layer feature separation.
- One-pass reconstruction with PSNR, SSIM, and LPIPS evaluation.

## Repository structure

```text
PAFS/
├── configs/
│   └── cifar100_demo.yaml
├── scripts/
│   ├── train_normal_fedsgd.py
│   ├── train_malicious_model.py
│   ├── run_poisoning.py
│   ├── train_generator_hff.py
│   └── reconstruct.py
├── src/
│   └── pafs/
│       ├── config.py
│       ├── data.py
│       ├── federated.py
│       ├── generator.py
│       ├── models.py
│       ├── reconstruction.py
│       └── utils.py
├── data/demo/
│   └── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
conda create -n pafs python=3.10 -y
conda activate pafs
pip install -r requirements.txt
```

## Demo workflow

The demo uses CIFAR100 downloaded by torchvision and reduced client dataset sizes for quick checking. The full paper-scale experiments require larger datasets, trained checkpoints, and longer training time.

```bash
python scripts/train_normal_fedsgd.py --config configs/cifar100_demo.yaml
python scripts/train_malicious_model.py --config configs/cifar100_demo.yaml
python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense none
python scripts/train_generator_hff.py --config configs/cifar100_demo.yaml
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense none
```

For robust aggregation variants:

```bash
python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense multikrum
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense multikrum

python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense fang
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense fang
```

## Notes

- This repository does not include ImageNet or pretrained generator weights.
- Large model checkpoints are intentionally ignored by `.gitignore`.
- The target sample in reconstruction is selected randomly from target-class samples by default, rather than using a fixed hard-coded index.
- Please use this code only for privacy auditing and academic research.

## Citation

Citation information will be added after publication.
