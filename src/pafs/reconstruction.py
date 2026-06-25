from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchvision import transforms

try:
    import lpips
except Exception:  # pragma: no cover
    lpips = None

from .data import get_cifar100, sample_iid_clients, choose_target_indices
from .federated import Client, Server
from .generator import load_generator
from .models import load_resnet50_frozen
from .utils import load_state_dict, make_dir, save_state_dict


def recover_feature_from_models(old_model_path: str | Path, new_model_path: str | Path, lr: float, target_class: int, device: torch.device) -> torch.Tensor:
    old = load_state_dict(old_model_path, device)
    new = load_state_dict(new_model_path, device)
    weight_grad = (old["fc.weight"] - new["fc.weight"]) / lr
    bias_grad = (old["fc.bias"] - new["fc.bias"]) / lr
    b = bias_grad[int(target_class)]
    w = weight_grad[int(target_class)]
    if torch.abs(b) < 1e-10:
        print("[warning] target-class bias gradient is close to zero; returning zero feature")
        return torch.zeros_like(w)
    return w / b





def compute_grads_for_selected_indices(model, dataset, indices, device: torch.device):
    """Compute one-batch gradients from explicitly selected local indices.

    This is used in the public demo to ensure that the randomly selected target
    sample is actually included in the one-step aggregate used for feature
    separation.
    """
    criterion = torch.nn.CrossEntropyLoss()
    model = model.to(device)
    model.train()
    images = []
    labels = []
    for idx in indices:
        image, label = dataset[int(idx)]
        images.append(image)
        labels.append(label)
    images = torch.stack(images, dim=0).to(device)
    labels = torch.stack(labels, dim=0).to(device)
    model.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    bn_data = [
        {"running_mean": module.running_mean.detach().clone(), "running_var": module.running_var.detach().clone()}
        for module in model.modules()
        if isinstance(module, torch.nn.BatchNorm2d)
    ]
    return grads, bn_data, float(loss.item())


def reconstruct_one_target(cfg: dict, device: torch.device, defense: str) -> Path:
    fl = cfg["federated"]
    out_root = Path(cfg["paths"]["output_dir"]) / f"reconstruction_{defense}"
    make_dir(out_root)

    dataset = get_cifar100(cfg["paths"]["data_root"], cfg["model"]["image_size"], train=True)
    clients_data = sample_iid_clients(dataset, fl["num_clients"], fl["client_dataset_size"], cfg["seed"])
    target_client_index = int(fl.get("target_client_index", 0))
    target_dataset = clients_data[target_client_index]
    labels = np.asarray(target_dataset.labels)
    selected, target_local_idx = choose_target_indices(labels, int(fl["target_class"]), int(fl["batch_size"]), int(cfg["seed"]))
    if target_local_idx is None:
        raise RuntimeError("No target-class sample found in the target client dataset.")
    target_image = target_dataset.transform(Image.fromarray(target_dataset.images[target_local_idx])).unsqueeze(0).to(device)

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    old_path = ckpt_dir / f"poisoned_global_{defense}.pth"
    if not old_path.exists():
        raise FileNotFoundError(f"Missing poisoned checkpoint: {old_path}")

    # Reconstruct the aggregate update from one additional communication step.
    global_model = load_resnet50_frozen(cfg["model"]["num_classes"], device)
    global_model.load_state_dict(load_state_dict(old_path, device))
    server = Server(global_model, cfg["model"]["lr"], device, defense="none")
    clients = []
    for idx, ds in enumerate(clients_data):
        client = Client(load_resnet50_frozen(cfg["model"]["num_classes"], device), ds, fl["batch_size"], cfg["model"]["lr"], device)
        client.set_model(server.get_model())
        clients.append(client)
    grads, bn = [], []
    for idx, client in enumerate(clients):
        client.set_model(server.get_model())
        if idx == target_client_index:
            # Force the selected target sample into the aggregate update.
            local_model = load_resnet50_frozen(cfg["model"]["num_classes"], device)
            local_model.load_state_dict(server.get_model())
            g, b, _ = compute_grads_for_selected_indices(local_model, target_dataset, selected, device)
        else:
            g, b, _ = client.train_one_batch()
        grads.append(g)
        bn.append(b)
    server.aggregate_and_update(grads, bn)
    new_path = ckpt_dir / f"one_step_after_{defense}.pth"
    save_state_dict(server.get_model(), new_path)

    feature = recover_feature_from_models(old_path, new_path, cfg["model"]["lr"], fl["target_class"], device)
    gen_ckpt = Path(cfg["paths"]["checkpoint_dir"]) / "generator_hff.pth"
    generator = load_generator(device, str(gen_ckpt) if gen_ckpt.exists() else cfg["generator"].get("pretrained_path"))
    with torch.no_grad():
        reconstructed = generator(feature.view(1, 2048, 7, 7).to(device)).clamp(0, 1)

    if cfg.get("reconstruction", {}).get("save_images", True):
        transforms.ToPILImage()(target_image.squeeze(0).cpu()).save(out_root / "target_image.png")
        transforms.ToPILImage()(reconstructed.squeeze(0).cpu()).save(out_root / "reconstructed_image.png")

    rec_np = reconstructed.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    tgt_np = target_image.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    psnr = peak_signal_noise_ratio(tgt_np, rec_np, data_range=1.0)
    ssim = structural_similarity(tgt_np, rec_np, channel_axis=2, data_range=1.0)
    lpips_value = None
    if cfg.get("reconstruction", {}).get("compute_lpips", True) and lpips is not None:
        loss_fn = lpips.LPIPS(net="alex").to(device)
        lpips_value = float(loss_fn(reconstructed * 2 - 1, target_image * 2 - 1).item())
    metrics = {"PSNR": [psnr], "SSIM": [ssim], "LPIPS": [lpips_value]}
    pd.DataFrame(metrics).to_csv(out_root / "metrics.csv", index=False)
    print(f"[reconstruction:{defense}] PSNR={psnr:.4f}, SSIM={ssim:.4f}, LPIPS={lpips_value}")
    return out_root
