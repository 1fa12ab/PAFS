"""Analytical FC-layer feature separation and one-pass generative reconstruction."""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import random_split
from torchvision import transforms

try:
    import lpips
except Exception:  # pragma: no cover
    lpips = None

from .data import choose_target_indices, load_dataset, sample_iid_clients
from .federated import Client, Server, get_bn_data
from .generator import load_generator
from .models import extract_hierarchical_features, load_resnet50_frozen
from .utils import load_state_dict, make_dir, save_comparison_image, save_state_dict


def recover_feature_from_models(
    old_model_path: str | Path,
    new_model_path: str | Path,
    lr: float,
    target_class: int,
    device: torch.device,
) -> torch.Tensor:
    """Analytically separate target-class features via Eq. (22) FC-layer gradient ratio."""
    old = load_state_dict(old_model_path, device)
    new = load_state_dict(new_model_path, device)
    weight_grad = (old["fc.weight"] - new["fc.weight"]) / float(lr)
    bias_grad = (old["fc.bias"] - new["fc.bias"]) / float(lr)
    b = bias_grad[int(target_class)]
    w = weight_grad[int(target_class)]
    if torch.abs(b) < 1e-10:
        raise RuntimeError(
            f"Target-class bias gradient is near zero (|{float(b.item()):.3e}| < 1e-10); "
            "feature separation cannot be reliably computed."
        )
    return w / b


def compute_grads_for_selected_indices(
    model: torch.nn.Module,
    dataset,
    indices,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], list, float]:
    """Compute one-batch gradients from explicitly selected local indices."""
    criterion = torch.nn.CrossEntropyLoss()
    model = model.to(device)
    model.train()
    images = []
    labels = []
    for idx in indices:
        image, label = dataset[int(idx)]
        images.append(image)
        labels.append(label)
    images_tensor = torch.stack(images, dim=0).to(device)
    labels_tensor = torch.stack(labels, dim=0).to(device)
    model.zero_grad()
    outputs = model(images_tensor)
    loss = criterion(outputs, labels_tensor)
    loss.backward()
    grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    return grads, get_bn_data(model), float(loss.item())


def compute_feature_metrics(
    recovered_feature: torch.Tensor,
    reference_feature: torch.Tensor,
) -> Dict[str, float]:
    """Compute feature-space MSE, cosine similarity, and L2 norm."""
    rec_flat = recovered_feature.detach().float().reshape(-1)
    ref_flat = reference_feature.detach().float().reshape(-1)
    cos_sim = float(
        torch.nn.functional.cosine_similarity(rec_flat.unsqueeze(0), ref_flat.unsqueeze(0), dim=1).item()
    )
    mse = float(torch.mean((rec_flat - ref_flat) ** 2).item())
    l2_norm = float(torch.norm(rec_flat - ref_flat).item())
    return {
        "feature_mse": mse,
        "feature_cosine_similarity": cos_sim,
        "feature_l2_distance": l2_norm,
    }


def resolve_generator_checkpoint(cfg: Dict[str, Any]) -> Path | None:
    """Resolve the generator checkpoint path and enforce missing-weight protection."""
    gcfg = cfg["generator"]
    rcfg = cfg.get("reconstruction", {})
    allow_random = bool(rcfg.get("allow_random_generator", False))

    candidates = []
    if gcfg.get("checkpoint_path"):
        candidates.append(Path(gcfg["checkpoint_path"]))
    candidates.append(Path(cfg["paths"]["checkpoint_dir"]) / "generator_hff.pth")
    if gcfg.get("pretrained_path"):
        candidates.append(Path(gcfg["pretrained_path"]))

    for path in candidates:
        if path.exists():
            return path

    if allow_random:
        return None

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"No trained generator checkpoint found (searched: {searched}). "
        "Refusing to report reconstruction metrics from a randomly initialized generator. "
        "Train a generator first, provide generator.checkpoint_path, or explicitly set "
        "reconstruction.allow_random_generator: true for smoke testing only."
    )


def reconstruct_one_target(cfg: Dict[str, Any], device: torch.device, defense: str) -> Path:
    """Perform one-step aggregate interception, analytical separation, and reconstruction."""
    # Verify generator weights before running federated reconstruction.
    gen_ckpt = resolve_generator_checkpoint(cfg)
    generator = load_generator(
        device,
        checkpoint_path=gen_ckpt,
        require_checkpoint=not bool(cfg.get("reconstruction", {}).get("allow_random_generator", False)),
    )

    fl = cfg["federated"]
    rcfg = cfg.get("reconstruction", {})
    num_clients = int(fl["num_clients"])
    num_malicious = max(1, int(num_clients * float(fl["malicious_ratio"])))
    num_classes = int(cfg["model"]["num_classes"])
    lr = float(cfg["model"]["lr"])
    target_class = int(fl["target_class"])
    dataset_name = str(cfg.get("dataset", {}).get("name", "cifar100")).lower()

    out_root = make_dir(Path(cfg["paths"]["output_dir"]) / f"reconstruction_{defense}")
    full_train = load_dataset(cfg, train=True)
    val_dataset = None
    train_for_clients = full_train
    if defense == "fang" and bool(rcfg.get("use_defense_in_reconstruction", True)):
        val_size = int(cfg.get("robust_aggregation", {}).get("fang_val_size", 100))
        train_for_clients, val_dataset = random_split(
            full_train,
            [len(full_train) - val_size, val_size],
            generator=torch.Generator().manual_seed(int(cfg["seed"])),
        )

    clients_data = sample_iid_clients(
        train_for_clients,
        num_clients,
        int(fl["client_dataset_size"]),
        int(cfg["seed"]),
    )
    target_client_index = int(fl.get("target_client_index", 0))
    target_dataset = clients_data[target_client_index]
    labels = np.asarray(target_dataset.labels)
    fixed_occ = None if bool(rcfg.get("random_target", True)) else rcfg.get("fixed_target_occurrence")
    selected, target_local_idx = choose_target_indices(
        labels,
        target_class,
        int(fl["batch_size"]),
        int(cfg["seed"]),
        fixed_target_occurrence=fixed_occ,
    )
    if target_local_idx is None:
        raise RuntimeError(f"No sample of target_class={target_class} found in target client dataset.")
    target_image = target_dataset.get_image_tensor(target_local_idx).unsqueeze(0).to(device)

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    old_path = ckpt_dir / f"poisoned_global_{defense}.pth"
    if not old_path.exists():
        raise FileNotFoundError(f"Missing poisoned checkpoint: {old_path}")

    t0 = time.time()
    global_model = load_resnet50_frozen(num_classes, device)
    global_model.load_state_dict(load_state_dict(old_path, device))
    step_defense = defense if bool(rcfg.get("use_defense_in_reconstruction", True)) else "none"
    server = Server(
        global_model,
        lr,
        device,
        defense=step_defense,
        num_malicious=num_malicious,
        val_dataset=val_dataset,
    )
    clients = [
        Client(load_resnet50_frozen(num_classes, device), ds, int(fl["batch_size"]), lr, device)
        for ds in clients_data
    ]

    grads, bn = [], []
    for idx, client in enumerate(clients):
        client.set_model(server.get_model())
        if idx == target_client_index:
            local_model = load_resnet50_frozen(num_classes, device)
            local_model.load_state_dict(server.get_model())
            g, b, _ = compute_grads_for_selected_indices(local_model, target_dataset, selected, device)
        else:
            g, b, _ = client.train_one_batch()
        grads.append(g)
        bn.append(b)
    server.aggregate_and_update(grads, bn)
    new_path = ckpt_dir / f"one_step_after_{defense}.pth"
    save_state_dict(server.get_model(), new_path)

    feature = recover_feature_from_models(old_path, new_path, lr, target_class, device)
    with torch.no_grad():
        reconstructed = generator(feature.view(1, 2048, 7, 7).to(device)).clamp(0, 1)
    elapsed_sec = time.time() - t0

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if bool(rcfg.get("save_images", True)):
        transforms.ToPILImage()(target_image.squeeze(0).cpu()).save(out_root / f"target_{run_stamp}.png")
        transforms.ToPILImage()(reconstructed.squeeze(0).cpu()).save(
            out_root / f"reconstructed_{run_stamp}.png"
        )
        save_comparison_image(target_image, reconstructed, out_root / f"comparison_{run_stamp}.png")

    rec_np = reconstructed.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    tgt_np = target_image.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    psnr_val = float(peak_signal_noise_ratio(tgt_np, rec_np, data_range=1.0))
    ssim_val = float(structural_similarity(tgt_np, rec_np, channel_axis=2, data_range=1.0))

    lpips_val: float | str = ""
    missing_reason = ""
    if bool(rcfg.get("compute_lpips", True)):
        if lpips is not None:
            loss_fn = lpips.LPIPS(net="alex").to(device)
            lpips_val = float(loss_fn(reconstructed * 2 - 1, target_image * 2 - 1).item())
        else:
            missing_reason = "lpips package unavailable"

    feat_mse: float | str = ""
    feat_cos: float | str = ""
    if bool(rcfg.get("compute_feature_metrics", True)):
        with torch.no_grad():
            ref_feat = extract_hierarchical_features(global_model, target_image)[-1]
        fmetrics = compute_feature_metrics(feature, ref_feat)
        feat_mse = fmetrics["feature_mse"]
        feat_cos = fmetrics["feature_cosine_similarity"]

    csv_path = out_root / "metrics.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp_utc",
                    "dataset",
                    "defense",
                    "result_type",
                    "num_samples",
                    "target_class",
                    "seed",
                    "PSNR",
                    "SSIM",
                    "LPIPS",
                    "feature_mse",
                    "feature_cosine_similarity",
                    "elapsed_sec",
                    "missing_reason",
                ]
            )
        writer.writerow(
            [
                run_stamp,
                dataset_name,
                defense,
                "single",
                1,
                target_class,
                int(cfg["seed"]),
                f"{psnr_val:.6f}",
                f"{ssim_val:.6f}",
                f"{lpips_val:.6f}" if isinstance(lpips_val, float) else "",
                f"{feat_mse:.6f}" if isinstance(feat_mse, float) else "",
                f"{feat_cos:.6f}" if isinstance(feat_cos, float) else "",
                f"{elapsed_sec:.4f}",
                missing_reason,
            ]
        )

    print(
        f"[reconstruction:{defense}] PSNR={psnr_val:.4f}, SSIM={ssim_val:.4f}, "
        f"LPIPS={lpips_val if lpips_val != '' else 'N/A'}, time={elapsed_sec:.2f}s"
    )
    return out_root
