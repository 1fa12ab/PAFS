# PAFS

Reference PyTorch implementation for:

**Generative Client-Side Gradient Leakage Attack via Poisoning-Driven Analytical Feature Separation in Federated Learning**  
*IEEE Internet of Things Journal*, 2026. DOI: [10.1109/JIOT.2026.3730897](https://doi.org/10.1109/JIOT.2026.3730897)

## Overview

PAFS is a client-side gradient leakage framework for FedSGD-style federated learning that combines:
1. **Local Generator Training with Hierarchical Feature Fidelity (HFF)** over five ResNet-50 stages (`MaxPool`, `Layer1`, `Layer2`, `Layer3`, `Layer4`).
2. **Targeted Poisoning Attack** under standard FedSGD (`none`) and Byzantine-robust aggregation (`multikrum`, `fang`).
3. **Analytical FC-Layer Feature Separation** from intercepted consecutive global models.
4. **One-Pass Generative Reconstruction** evaluated with PSNR, SSIM, LPIPS (AlexNet), and optional feature-space MSE / cosine similarity.

## Repository Structure

```text
PAFS/
├── configs/
│   ├── cifar100_demo.yaml          # Lightweight public demo (pipeline check only)
│   ├── cifar100_paper.yaml         # Paper-scale CIFAR-100 settings
│   ├── imagenet_paper.yaml         # Paper-scale ImageNet settings
│   └── generator_hff_imagenet.yaml # Standalone ImageNet HFF generator training
├── scripts/
│   ├── check_config.py
│   ├── train_normal_fedsgd.py
│   ├── train_malicious_model.py
│   ├── run_poisoning.py
│   ├── train_generator_hff.py
│   └── reconstruct.py
├── src/pafs/
│   ├── config.py                   # YAML loading and strict schema validation
│   ├── data.py                     # CIFAR-100 / ImageNet loading & stratified sampling
│   ├── models.py                   # Frozen ResNet-50 & 5-stage feature extractor
│   ├── federated.py                # FedSGD client/server, poisoning, Multi-Krum & Fang
│   ├── generator.py                # Generator network & Eq. (23) HFF training loop
│   ├── reconstruction.py           # Analytical feature separation & metric evaluation
│   └── utils.py                    # Seeding, checkpoints, model discrepancy & plotting
├── tests/
│   ├── test_config.py
│   ├── test_hff_equivalence.py
│   └── test_repo_integrity.py
├── data/demo/README.md
├── requirements.txt
├── pyproject.toml
└── RESEARCH_USE_ONLY.md
```

## Installation

```bash
conda create -n pafs python=3.10 -y
conda activate pafs
pip install -r requirements.txt
pip install -e .
```

Validate configuration files and run unit tests:

```bash
python scripts/check_config.py --config configs/cifar100_demo.yaml configs/cifar100_paper.yaml configs/imagenet_paper.yaml configs/generator_hff_imagenet.yaml
python -m unittest discover -s tests -v
```

## Datasets and Preprocessing

- **CIFAR-100**: Downloaded automatically via `torchvision.datasets.CIFAR100` to `paths.data_root`.
- **ImageNet**: Not bundled. Prepare `train/` and `val/` subdirectories in standard `ImageFolder` format and point `paths.data_root` (and `generator.aux_data_root`) to that location.
- **Input resolution & range**: All images are resized to `224 x 224` and scaled to `[0, 1]` via `ToTensor()`. Because historical scripts varied in whether `Resize` preceded or followed `ToTensor`, `dataset.resize_before_to_tensor` makes the transform order explicit in every config.
- **Auxiliary dataset for generator training**: Paper main experiments use a stratified `20%` ImageNet subset (`aux_sample_rate: 0.2`); `0.05` and `0.10` are supported for sensitivity ablations.

## HFF Loss Implementation Note

Equation (23) in the paper is implemented in `src/pafs/generator.py` (`compute_hff_loss_from_stage_mses` and `compute_hff_loss`) with explicit five-stage weights:

```text
L = L_pixel + lambda_h * (w1 * L1 + w2 * L2 + w3 * L3 + w4 * L4 + w5 * L5)
```

| Weight | ResNet-50 Stage | Default Value | Effective Weight (`lambda_h = 0.01`) |
| :--- | :--- | :---: | :---: |
| `w1` | `MaxPool` | `5.0` | `0.05` |
| `w2` | `Layer1` | `5.0` | `0.05` |
| `w3` | `Layer2` | `5.0` | `0.05` |
| `w4` | `Layer3` | `5.0` | `0.05` |
| `w5` | `Layer4` | `1.0` | `0.01` |

While Eq. (23) in the paper is written in L2-norm notation, the implementation computes per-stage **MSE** (squared L2 norm divided by the number of elements in each feature tensor), matching the original training code (with TV weight fixed to `0`).

## Pretrained and Final Generator Weights

This source archive does **not** include pretrained or final generator checkpoints.

| Evaluation Dataset | Planned Release Filename | Release Status |
| :--- | :--- | :--- |
| CIFAR-100 | `generator_cifar100.pth` | To be released separately by the authors |
| ImageNet | `generator_imagenet.pth` | To be released separately by the authors |

- The federated pipeline (`train_normal_fedsgd.py` -> `train_malicious_model.py` -> `run_poisoning.py`) is fully trainable end-to-end on both CIFAR-100 and ImageNet starting from standard `torchvision` `ResNet50_Weights.IMAGENET1K_V1` weights.
- In the paper (Section IV-A), the generator is initialized from pretrained weights from reference [21] and fine-tuned for 12 epochs (`generator.pretrained_path` + `generator.init_source: pretrained_ref21` or `auto`). If no pretrained generator checkpoint is supplied (`pretrained_path: null` with `init_source: auto`), training starts from random initialization and truthfully logs `init_source=random` in `history.csv` (results from 12 epochs of random initialization may differ from fine-tuning). Setting `init_source: pretrained_ref21` with `pretrained_path: null` is rejected at config validation time.
- `scripts/reconstruct.py` refuses to run with a randomly initialized generator by default (`reconstruction.allow_random_generator: false`) so that unverified random-model metrics are never reported.
- `Generator` preserves the `conv.*` parameter naming of the original training checkpoints and automatically adapts legacy `net.*` demo checkpoints.

## Evaluation Scope and Usage

Please distinguish clearly between:
- **Public demo (`configs/cifar100_demo.yaml`)**: Small-scale CIFAR-100 subset (10 clients, 256 samples/client, 1 epoch, 1 poisoning round) intended only for fast pipeline verification. Its outputs do **not** reproduce Table III.
- **Paper-reported settings (`configs/cifar100_paper.yaml`, `configs/imagenet_paper.yaml`, `configs/generator_hff_imagenet.yaml`)**: Match the documented paper hyperparameters (e.g., CIFAR-100 `N=50, lr=0.005`; ImageNet `N=10, lr=0.1`; generator `12 epochs, batch_size=24, Adam lr=1e-4`). Note that Table VIII does not report Multi-Krum or Fang evaluations on ImageNet, and full GPU end-to-end verification of this refactored package has not yet been executed in this archive.

### Quick Demo Workflow

```bash
python scripts/train_normal_fedsgd.py --config configs/cifar100_demo.yaml
python scripts/train_malicious_model.py --config configs/cifar100_demo.yaml
python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense none
python scripts/train_generator_hff.py --config configs/cifar100_demo.yaml
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense none
```

Robust aggregation variants (`multikrum`, `fang`):

```bash
python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense multikrum
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense multikrum

python scripts/run_poisoning.py --config configs/cifar100_demo.yaml --defense fang
python scripts/reconstruct.py --config configs/cifar100_demo.yaml --defense fang
```

## Citation

```bibtex
@article{wu2026pafs,
  author  = {Wu, Liwen and Xin, Yubo and Zhou, Kaixiang and Gong, Haixiao and Nie, Yuqi and Yao, Shaowen and He, Jie and Xu, Caixu and Lv, Xingguo and Gao, Zhan and Yang, Jiewen},
  title   = {Generative Client-Side Gradient Leakage Attack via Poisoning-Driven Analytical Feature Separation in Federated Learning},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  doi     = {10.1109/JIOT.2026.3730897}
}
```

## Research-Use Notice

Please read [RESEARCH_USE_ONLY.md](RESEARCH_USE_ONLY.md). This codebase is provided strictly for academic research and privacy auditing in controlled environments.
