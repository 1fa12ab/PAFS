"""Generator architecture and Hierarchical Feature Fidelity (HFF) training."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .config import get_hff_weights, resolve_generator_init_source
from .data import get_cifar100, get_imagenet_subset_loaders
from .models import extract_hierarchical_features
from .utils import load_state_dict, make_dir, show_imgs


class Generator(nn.Module):
    """Feature-to-image deconvolutional residual generator.

    Uses ``self.conv`` as the sequential container name to preserve exact
    parameter naming compatibility with author-released checkpoints.
    """

    class ResConv(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.act = nn.LeakyReLU(inplace=True)
            self.conv = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                self.act,
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.conv(x) + x)

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(1024),
            self.ResConv(1024),
            self.ResConv(1024),
            nn.ConvTranspose2d(1024, 512, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(512),
            self.ResConv(512),
            self.ResConv(512),
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(256),
            self.ResConv(256),
            self.ResConv(256),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(128),
            self.ResConv(128),
            self.ResConv(128),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(64),
            self.ResConv(64),
            self.ResConv(64),
            nn.Conv2d(64, 3, 1),
            nn.Sigmoid(),
        )
        self._initialize_weights()

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = feature.view(-1, 2048, 7, 7)
        return self.conv(feature)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


def adapt_generator_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize generator checkpoint keys between ``conv.*`` and legacy ``net.*`` prefixes."""
    if not state_dict:
        return state_dict
    has_conv = any(k.startswith("conv.") for k in state_dict)
    has_net = any(k.startswith("net.") for k in state_dict)
    if has_net and not has_conv:
        return {
            (f"conv.{k[4:]}" if k.startswith("net.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict


def load_generator(
    device: torch.device,
    checkpoint_path: str | Path | None = None,
    require_checkpoint: bool = False,
) -> Generator:
    """Instantiate and optionally load a pretrained or trained generator.

    Args:
        device: Target compute device.
        checkpoint_path: Optional path to a saved generator state dict.
        require_checkpoint: If True, raise ``FileNotFoundError`` when
            ``checkpoint_path`` is missing or does not exist.
    """
    generator = Generator().to(device)
    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Generator checkpoint not found: {ckpt}. "
                "Provide a valid trained checkpoint before running reconstruction."
            )
        state = adapt_generator_state_dict(load_state_dict(ckpt, device))
        generator.load_state_dict(state, strict=True)
    elif require_checkpoint:
        raise FileNotFoundError(
            "No generator checkpoint was provided. "
            "Refusing to evaluate reconstruction with a randomly initialized generator."
        )
    generator.eval()
    return generator


def compute_hff_loss_from_stage_mses(
    pixel_loss: Any,
    l1_maxpool: Any,
    l2_layer1: Any,
    l3_layer2: Any,
    l4_layer3: Any,
    l5_layer4: Any,
    lambda_h: float = 0.01,
    w1: float = 5.0,
    w2: float = 5.0,
    w3: float = 5.0,
    w4: float = 5.0,
    w5: float = 1.0,
) -> Tuple[Any, Any]:
    """Compute the unified Eq. (23) HFF objective from per-stage MSE terms.

    Formula:
        L = L_pixel + lambda_h * (w1*L1 + w2*L2 + w3*L3 + w4*L4 + w5*L5)

    where stages 1..5 correspond to ``maxpool``, ``layer1``, ``layer2``,
    ``layer3``, and ``layer4``. With ``lambda_h=0.01`` and
    ``(w1, w2, w3, w4, w5) = (5, 5, 5, 5, 1)``, the effective stage
    coefficients are ``(0.05, 0.05, 0.05, 0.05, 0.01)``, which is numerically
    equivalent to the historical training script (with TV weight = 0).

    Note:
        Eq. (23) in the paper uses L2-norm notation while the implementation
        uses per-stage mean squared error (MSE), i.e., squared L2 norm divided
        by element count.
    """
    hff_weighted = (
        float(w1) * l1_maxpool
        + float(w2) * l2_layer1
        + float(w3) * l3_layer2
        + float(w4) * l4_layer3
        + float(w5) * l5_layer4
    )
    total_loss = pixel_loss + float(lambda_h) * hff_weighted
    return total_loss, hff_weighted


def compute_hff_loss(
    reconstructed: torch.Tensor,
    target: torch.Tensor,
    rec_features: Sequence[torch.Tensor],
    real_features: Sequence[torch.Tensor],
    lambda_h: float = 0.01,
    w1: float = 5.0,
    w2: float = 5.0,
    w3: float = 5.0,
    w4: float = 5.0,
    w5: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute pixel MSE and five-stage HFF MSE loss on ResNet-50 features."""
    if len(rec_features) != 5 or len(real_features) != 5:
        raise ValueError(
            f"Expected 5 hierarchical feature stages (maxpool, layer1..layer4), "
            f"got rec={len(rec_features)}, real={len(real_features)}."
        )
    criterion = nn.MSELoss()
    pixel_loss = criterion(reconstructed, target)
    l1 = criterion(rec_features[0], real_features[0].detach())
    l2 = criterion(rec_features[1], real_features[1].detach())
    l3 = criterion(rec_features[2], real_features[2].detach())
    l4 = criterion(rec_features[3], real_features[3].detach())
    l5 = criterion(rec_features[4], real_features[4].detach())

    total_loss, hff_weighted = compute_hff_loss_from_stage_mses(
        pixel_loss=pixel_loss,
        l1_maxpool=l1,
        l2_layer1=l2,
        l3_layer2=l3,
        l4_layer3=l4,
        l5_layer4=l5,
        lambda_h=lambda_h,
        w1=w1,
        w2=w2,
        w3=w3,
        w4=w4,
        w5=w5,
    )
    metrics = {
        "total_loss": float(total_loss.item()),
        "pixel_loss": float(pixel_loss.item()),
        "hff_loss": float(hff_weighted.item()),
        "l1_maxpool": float(l1.item()),
        "l2_layer1": float(l2.item()),
        "l3_layer2": float(l3.item()),
        "l4_layer3": float(l4.item()),
        "l5_layer4": float(l5.item()),
    }
    return total_loss, metrics


def _build_auxiliary_loaders(cfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    gcfg = cfg["generator"]
    aux_dataset = str(gcfg.get("aux_dataset", "cifar100_demo")).lower()
    image_size = int(cfg.get("dataset", {}).get("image_size", cfg["model"]["image_size"]))
    resize_first = bool(cfg.get("dataset", {}).get("resize_before_to_tensor", True))
    batch_size = int(gcfg["batch_size"])
    seed = int(cfg["seed"])

    if aux_dataset == "imagenet":
        aux_root = gcfg.get("aux_data_root", cfg["paths"]["data_root"])
        sample_rate = float(gcfg.get("aux_sample_rate", 0.2))
        return get_imagenet_subset_loaders(
            imagenet_root=aux_root,
            batch_size=batch_size,
            image_size=image_size,
            sample_rate=sample_rate,
            seed=seed,
            num_workers=int(gcfg.get("num_workers", 4)),
            pin_memory=torch.cuda.is_available(),
            resize_before_to_tensor=resize_first,
        )

    data_root = gcfg.get("aux_data_root", cfg["paths"]["data_root"])
    full_train = get_cifar100(data_root, image_size=image_size, train=True, resize_before_to_tensor=resize_first)
    full_val = get_cifar100(data_root, image_size=image_size, train=False, resize_before_to_tensor=resize_first)
    if aux_dataset == "cifar100_demo":
        subset_size = min(len(full_train), int(cfg["federated"].get("client_dataset_size", 256)))
        val_size = min(len(full_val), max(batch_size, subset_size // 4))
        train_ds = Subset(full_train, list(range(subset_size)))
        val_ds = Subset(full_val, list(range(val_size)))
    else:
        train_ds, val_ds = full_train, full_val

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_dl, val_dl


def train_generator_hff(
    cfg: Dict[str, Any],
    backbone: nn.Module,
    device: torch.device,
    output_path: str | Path,
) -> Path:
    """Train the HFF-guided generator with explicit train/validation tracking.

    Supports both the lightweight CIFAR-100 demo subset and stratified ImageNet
    auxiliary subsets. Validation previews are rendered from validation batches.
    """
    gcfg = cfg["generator"]
    w1, w2, w3, w4, w5 = get_hff_weights(cfg)
    lambda_h = float(gcfg.get("lambda_h", 0.01))
    epochs = int(gcfg["epochs"])

    train_dl, val_dl = _build_auxiliary_loaders(cfg)

    backbone = backbone.to(device)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    init_source, pretrained_path = resolve_generator_init_source(cfg)
    generator = load_generator(
        device,
        checkpoint_path=pretrained_path,
        require_checkpoint=pretrained_path is not None,
    )
    generator.train()

    optimizer = torch.optim.Adam(generator.parameters(), lr=float(gcfg["lr"]))

    output_path = Path(output_path)
    make_dir(output_path.parent)
    log_dir = make_dir(Path(cfg["paths"]["output_dir"]) / "generator_hff")
    preview_dir = make_dir(log_dir / "previews")
    history_path = log_dir / "history.csv"
    write_header = not history_path.exists()

    with history_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if write_header:
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_pixel_loss",
                    "train_hff_loss",
                    "val_loss",
                    "val_pixel_loss",
                    "val_hff_loss",
                    "lambda_h",
                    "w1",
                    "w2",
                    "w3",
                    "w4",
                    "w5",
                    "init_source",
                    "elapsed_sec",
                ]
            )

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            generator.train()
            tr_total = tr_pixel = tr_hff = 0.0
            last_train_rec = last_train_img = None

            for images, _ in train_dl:
                images = images.to(device)
                with torch.no_grad():
                    real_features = extract_hierarchical_features(backbone, images)
                    target_feature = real_features[-1]
                reconstructed = generator(target_feature)
                rec_features = extract_hierarchical_features(backbone, reconstructed)
                loss, comp = compute_hff_loss(
                    reconstructed=reconstructed,
                    target=images,
                    rec_features=rec_features,
                    real_features=real_features,
                    lambda_h=lambda_h,
                    w1=w1,
                    w2=w2,
                    w3=w3,
                    w4=w4,
                    w5=w5,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                tr_total += comp["total_loss"]
                tr_pixel += comp["pixel_loss"]
                tr_hff += comp["hff_loss"]
                last_train_rec = reconstructed.detach().cpu()
                last_train_img = images.detach().cpu()

            tr_steps = max(1, len(train_dl))
            tr_total /= tr_steps
            tr_pixel /= tr_steps
            tr_hff /= tr_steps

            if last_train_rec is not None and last_train_img is not None:
                show_imgs(last_train_rec, last_train_img, save=True, dir_path=preview_dir, filename=f"epoch_{epoch}_train")

            generator.eval()
            va_total = va_pixel = va_hff = 0.0
            last_val_rec = last_val_img = None
            with torch.no_grad():
                for images, _ in val_dl:
                    images = images.to(device)
                    real_features = extract_hierarchical_features(backbone, images)
                    reconstructed = generator(real_features[-1])
                    rec_features = extract_hierarchical_features(backbone, reconstructed)
                    _, comp = compute_hff_loss(
                        reconstructed=reconstructed,
                        target=images,
                        rec_features=rec_features,
                        real_features=real_features,
                        lambda_h=lambda_h,
                        w1=w1,
                        w2=w2,
                        w3=w3,
                        w4=w4,
                        w5=w5,
                    )
                    va_total += comp["total_loss"]
                    va_pixel += comp["pixel_loss"]
                    va_hff += comp["hff_loss"]
                    last_val_rec = reconstructed.detach().cpu()
                    last_val_img = images.detach().cpu()

            va_steps = max(1, len(val_dl))
            va_total /= va_steps
            va_pixel /= va_steps
            va_hff /= va_steps

            if last_val_rec is not None and last_val_img is not None:
                show_imgs(last_val_rec, last_val_img, save=True, dir_path=preview_dir, filename=f"epoch_{epoch}_val")

            elapsed = time.time() - t0
            print(
                f"[generator] epoch={epoch}/{epochs} "
                f"train_loss={tr_total:.6f} (pixel={tr_pixel:.6f}, hff={tr_hff:.6f}) | "
                f"val_loss={va_total:.6f} (pixel={va_pixel:.6f}, hff={va_hff:.6f}) | "
                f"time={elapsed:.2f}s"
            )
            writer.writerow(
                [
                    epoch,
                    f"{tr_total:.6f}",
                    f"{tr_pixel:.6f}",
                    f"{tr_hff:.6f}",
                    f"{va_total:.6f}",
                    f"{va_pixel:.6f}",
                    f"{va_hff:.6f}",
                    lambda_h,
                    w1,
                    w2,
                    w3,
                    w4,
                    w5,
                    init_source,
                    f"{elapsed:.2f}",
                ]
            )
            csv_file.flush()

            epoch_ckpt = output_path.parent / f"{output_path.stem}_epoch_{epoch}.pth"
            torch.save(generator.state_dict(), epoch_ckpt)

    torch.save(generator.state_dict(), output_path)
    return output_path
