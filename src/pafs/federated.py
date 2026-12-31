"""Federated learning (FedSGD), malicious model crafting, and poisoning under defenses."""

from __future__ import annotations

import copy
import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from .data import load_dataset, make_loader, sample_iid_clients, sample_without_target
from .models import compute_conv_checksum, load_resnet50_frozen
from .utils import compute_model_discrepancy, load_state_dict, make_dir, save_state_dict

TensorDict = Dict[str, torch.Tensor]


def get_bn_data(model: nn.Module) -> List[Dict[str, torch.Tensor]]:
    """Snapshot BatchNorm2d running statistics from a model."""
    return [
        {
            "running_mean": module.running_mean.detach().clone(),
            "running_var": module.running_var.detach().clone(),
        }
        for module in model.modules()
        if isinstance(module, nn.BatchNorm2d)
    ]


class Client:
    """Benign FedSGD client updating the frozen-backbone FC classifier."""

    def __init__(self, model: nn.Module, dataset, batch_size: int, lr: float, device: torch.device):
        self.model = copy.deepcopy(model).to(device)
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.device = device
        self.loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
        self.iterator = iter(self.loader)
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss()

    def set_model(self, state: TensorDict) -> None:
        self.model.load_state_dict(state)

    def next_batch(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)

    def train_one_batch(self) -> Tuple[TensorDict, list, float]:
        self.model.train()
        images, labels = self.next_batch()
        images, labels = images.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(images)
        loss = self.criterion(outputs, labels)
        loss.backward()
        grads = {
            name: param.grad.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad and param.grad is not None
        }
        return grads, get_bn_data(self.model), float(loss.item())


class MaliciousModelClient:
    """Malicious client performing direct or Byzantine-aligned model poisoning."""

    def __init__(
        self,
        global_model: nn.Module,
        malicious_model_path: str | Path,
        lr: float,
        device: torch.device,
        use_gradient_alignment: bool = True,
    ):
        self.global_model = copy.deepcopy(global_model).to(device)
        self.malicious_model = load_resnet50_frozen(
            num_classes=global_model.fc.out_features,
            device=device,
        )
        self.malicious_model.load_state_dict(load_state_dict(malicious_model_path, device), strict=True)
        for param in self.malicious_model.parameters():
            param.requires_grad = False
        self.malicious_model.eval()
        self.lr = float(lr)
        self.device = device
        self.use_gradient_alignment = bool(use_gradient_alignment)
        self.prev_global_state: TensorDict | None = None
        self.criterion = nn.CrossEntropyLoss()

    def set_model(self, state: TensorDict) -> None:
        self.global_model.load_state_dict(state)

    def compute_attack_grads(
        self,
        benign_batch=None,
        gamma_steps: int = 8,
    ) -> Tuple[TensorDict, list, float]:
        current = self.global_model.state_dict()
        malicious = self.malicious_model.state_dict()
        raw_poison = {name: current[name] - malicious[name] for name in ("fc.weight", "fc.bias")}

        if not self.use_gradient_alignment:
            scaled = {name: tensor / self.lr for name, tensor in raw_poison.items()}
            self.prev_global_state = copy.deepcopy(current)
            return scaled, get_bn_data(self.global_model), 0.0

        if self.prev_global_state is None or benign_batch is None:
            self.prev_global_state = copy.deepcopy(current)
            return raw_poison, get_bn_data(self.global_model), 0.0

        benign = self._compute_benign_grad(benign_batch)
        previous_aggregate = {
            name: (self.prev_global_state[name] - current[name]) / self.lr
            for name in ("fc.weight", "fc.bias")
        }
        unit_poison = {name: tensor / (torch.norm(tensor) + 1e-8) for name, tensor in raw_poison.items()}

        gamma = torch.tensor(100.0, device=self.device, requires_grad=True)
        beta = torch.tensor(1.0, device=self.device, requires_grad=True)
        for _ in range(gamma_steps):
            loss = sum(
                torch.norm(gamma * unit_poison[name] + beta * benign[name] - previous_aggregate[name]) ** 2
                for name in ("fc.weight", "fc.bias")
            )
            loss.backward()
            with torch.no_grad():
                gamma -= 0.05 * gamma.grad
                beta -= 0.05 * beta.grad
                gamma.clamp_(0.0, 500.0)
                beta.clamp_(0.1, 10.0)
                gamma.grad.zero_()
                beta.grad.zero_()

        crafted = {
            name: gamma.item() * unit_poison[name] + beta.item() * benign[name]
            for name in ("fc.weight", "fc.bias")
        }
        self.prev_global_state = copy.deepcopy(current)
        return crafted, get_bn_data(self.global_model), 0.0

    def _compute_benign_grad(self, batch) -> TensorDict:
        self.global_model.train()
        images, labels = batch
        images, labels = images.to(self.device), labels.to(self.device)
        self.global_model.zero_grad()
        outputs = self.global_model(images)
        loss = self.criterion(outputs, labels)
        loss.backward()
        return {
            name: param.grad.detach().clone()
            for name, param in self.global_model.named_parameters()
            if param.requires_grad and param.grad is not None
        }


class Server:
    """Central FedSGD server supporting mean, Multi-Krum, and Fang aggregation."""

    def __init__(
        self,
        model: nn.Module,
        lr: float,
        device: torch.device,
        defense: str = "none",
        num_malicious: int = 0,
        val_dataset=None,
    ):
        self.model = model.to(device)
        self.lr = float(lr)
        self.device = device
        self.defense = defense
        self.num_malicious = int(num_malicious)
        self.val_dataset = val_dataset
        self.param_names = ("fc.weight", "fc.bias")

    def get_model(self) -> TensorDict:
        return self.model.state_dict()

    def aggregate_and_update(self, gradients: List[TensorDict], bn_data_list: list) -> List[int]:
        if self.defense == "none":
            selected = list(range(len(gradients)))
            aggregate = self._mean_grad(gradients)
        elif self.defense == "multikrum":
            aggregate, selected = self._multi_krum(gradients)
        elif self.defense == "fang":
            aggregate, selected = self._fang_leave_one_out(gradients)
        else:
            raise ValueError(f"Unsupported defense: {self.defense}")

        self._update_bn(bn_data_list)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in aggregate:
                    param -= self.lr * aggregate[name]
        return selected

    def _mean_grad(self, gradients: List[TensorDict]) -> TensorDict:
        avg: TensorDict = {}
        for name in self.param_names:
            values = [g[name] for g in gradients if name in g]
            if values:
                avg[name] = torch.stack(values).mean(dim=0)
        return avg

    def _grad_distance(self, g1: TensorDict, g2: TensorDict) -> float:
        total = 0.0
        for name in self.param_names:
            if name in g1 and name in g2:
                total += float(torch.norm(g1[name] - g2[name]) ** 2)
        return total

    def _multi_krum(self, gradients: List[TensorDict]) -> Tuple[TensorDict, List[int]]:
        n = len(gradients)
        f = self.num_malicious
        remaining = list(range(n))
        selected: List[int] = []
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dist[i, j] = dist[j, i] = self._grad_distance(gradients[i], gradients[j])
        while len(remaining) > 2 * f + 2:
            sub = dist[np.ix_(remaining, remaining)]
            sorted_dist = np.sort(sub, axis=1)[:, 1:]
            k = max(1, len(remaining) - 2 - f)
            scores = np.sum(sorted_dist[:, :k], axis=1)
            best_local = int(np.argmin(scores))
            selected.append(remaining[best_local])
            remaining.pop(best_local)
        if not selected:
            selected = remaining
        return self._mean_grad([gradients[i] for i in selected]), selected

    def _fang_leave_one_out(self, gradients: List[TensorDict]) -> Tuple[TensorDict, List[int]]:
        if self.val_dataset is None:
            return self._mean_grad(gradients), list(range(len(gradients)))
        n = len(gradients)
        if n <= 2 * self.num_malicious:
            raise ValueError(f"Too many attackers for Fang aggregation: n={n}, f={self.num_malicious}")
        val_loader = DataLoader(self.val_dataset, batch_size=128, shuffle=False, num_workers=0)
        base_state = copy.deepcopy(self.model.state_dict())
        base_grad = self._mean_grad(gradients)
        acc_a, loss_a = self._eval_after_step(base_state, base_grad, val_loader)
        scores = []
        for i in range(n):
            sub_grad = self._mean_grad(gradients[:i] + gradients[i + 1 :])
            acc_b, loss_b = self._eval_after_step(base_state, sub_grad, val_loader)
            scores.append((acc_a - acc_b, loss_a - loss_b))
        acc = np.array([s[0] for s in scores])
        loss = np.array([s[1] for s in scores])
        acc_norm = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
        loss_norm = (loss - loss.min()) / (loss.max() - loss.min() + 1e-8)
        ranking = acc_norm - loss_norm
        keep = np.argsort(ranking)[::-1][: n - self.num_malicious].tolist()
        self.model.load_state_dict(base_state)
        return self._mean_grad([gradients[i] for i in keep]), keep

    def _eval_after_step(
        self,
        state: TensorDict,
        grad: TensorDict,
        loader: DataLoader,
    ) -> Tuple[float, float]:
        self.model.load_state_dict(state)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in grad:
                    param -= self.lr * grad[name]
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        correct = 0
        total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                total += labels.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                loss_sum += float(loss.item()) * labels.size(0)
        return correct / max(1, total), loss_sum / max(1, total)

    def _update_bn(self, bn_data_list: list) -> None:
        if not bn_data_list:
            return
        means, vars_ = [], []
        for i in range(len(bn_data_list[0])):
            means.append(torch.stack([d[i]["running_mean"] for d in bn_data_list], dim=0).mean(dim=0))
            vars_.append(torch.stack([d[i]["running_var"] for d in bn_data_list], dim=0).mean(dim=0))
        idx = 0
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.copy_(means[idx])
                module.running_var.copy_(vars_[idx])
                idx += 1


def evaluate_classifier(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    target_class: int | None = None,
) -> Dict[str, float]:
    """Evaluate overall and optional target-class loss and accuracy."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total = correct = 0
    loss_sum = 0.0
    target_total = target_correct = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_sum += float(loss.item()) * labels.size(0)
            preds = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            if target_class is not None:
                mask = labels == int(target_class)
                target_total += int(mask.sum().item())
                target_correct += int((preds[mask] == labels[mask]).sum().item())
    result = {
        "loss": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "num_samples": float(total),
    }
    if target_class is not None:
        result["target_acc"] = target_correct / max(1, target_total)
        result["target_samples"] = float(target_total)
    return result


def train_normal_fedsgd(cfg: Dict[str, Any], device: torch.device) -> Path:
    """Run normal FedSGD training and log train/val loss and accuracy."""
    seed = int(cfg["seed"])
    fl = cfg["federated"]
    train_dataset = load_dataset(cfg, train=True)
    val_dataset = load_dataset(cfg, train=False)

    clients_data = sample_iid_clients(
        train_dataset,
        int(fl["num_clients"]),
        int(fl["client_dataset_size"]),
        seed,
    )
    batch_size = int(fl.get("normal_batch_size", fl["batch_size"]))
    num_classes = int(cfg["model"]["num_classes"])
    lr = float(cfg["model"]["lr"])

    global_model = load_resnet50_frozen(num_classes, device)
    initial_checksum = compute_conv_checksum(global_model)
    server = Server(global_model, lr, device)
    clients = [
        Client(load_resnet50_frozen(num_classes, device), ds, batch_size, lr, device)
        for ds in clients_data
    ]

    batches_per_epoch = max(1, len(clients_data[0]) // batch_size)
    max_batches = fl.get("max_batches_per_epoch")
    if max_batches is not None:
        batches_per_epoch = min(batches_per_epoch, int(max_batches))

    eval_train_loader = make_loader(clients_data[0], batch_size=min(64, len(clients_data[0])), shuffle=False)
    eval_val_loader = make_loader(val_dataset, batch_size=64, shuffle=False)

    log_dir = make_dir(Path(cfg["paths"]["output_dir"]) / "normal_fedsgd")
    log_path = log_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "comm_rounds", "train_loss", "train_acc", "val_loss", "val_acc", "elapsed_sec"])

        for epoch in range(1, int(fl["normal_epochs"]) + 1):
            t0 = time.time()
            for _ in range(batches_per_epoch):
                grads, bn = [], []
                for client in clients:
                    client.set_model(server.get_model())
                    g, b, _ = client.train_one_batch()
                    grads.append(g)
                    bn.append(b)
                server.aggregate_and_update(grads, bn)

            tr_metrics = evaluate_classifier(server.model, eval_train_loader, device)
            va_metrics = evaluate_classifier(server.model, eval_val_loader, device)
            elapsed = time.time() - t0
            print(
                f"[normal] epoch={epoch}/{fl['normal_epochs']} rounds={batches_per_epoch} "
                f"train_loss={tr_metrics['loss']:.4f} train_acc={tr_metrics['acc']:.4f} "
                f"val_loss={va_metrics['loss']:.4f} val_acc={va_metrics['acc']:.4f} ({elapsed:.2f}s)"
            )
            writer.writerow(
                [
                    epoch,
                    batches_per_epoch,
                    f"{tr_metrics['loss']:.6f}",
                    f"{tr_metrics['acc']:.6f}",
                    f"{va_metrics['loss']:.6f}",
                    f"{va_metrics['acc']:.6f}",
                    f"{elapsed:.2f}",
                ]
            )

    final_checksum = compute_conv_checksum(server.model)
    if abs(initial_checksum - final_checksum) > 1e-4:
        raise RuntimeError("Frozen convolutional backbone parameters changed during normal FedSGD.")

    out = Path(cfg["paths"]["checkpoint_dir"]) / "normal_global_model.pth"
    save_state_dict(server.get_model(), out)
    return out


def train_malicious_model(cfg: Dict[str, Any], device: torch.device) -> Path:
    """Train the attacker's local malicious model excluding the target class."""
    target = int(cfg["federated"]["target_class"])
    mcfg = cfg["malicious_model"]
    dataset = load_dataset(cfg, train=True)
    no_target = sample_without_target(dataset, target, int(mcfg["dataset_size"]), int(cfg["seed"]))
    loader = make_loader(no_target, int(mcfg["batch_size"]), shuffle=True)

    model = load_resnet50_frozen(int(cfg["model"]["num_classes"]), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=float(mcfg["lr"]))

    for epoch in range(1, int(mcfg["epochs"]) + 1):
        model.train()
        running = 0.0
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            total += labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
        print(
            f"[malicious] epoch={epoch}/{mcfg['epochs']} "
            f"loss={running / max(1, len(loader)):.6f} acc={correct / max(1, total):.4f}"
        )

    out = Path(cfg["paths"]["checkpoint_dir"]) / f"malicious_model_target_{target}.pth"
    save_state_dict(model.state_dict(), out)
    return out


def run_poisoning(cfg: Dict[str, Any], device: torch.device, defense: str) -> Tuple[Path, Path]:
    """Run iterative poisoning under the chosen aggregation rule."""
    fl = cfg["federated"]
    num_clients = int(fl["num_clients"])
    num_malicious = max(1, int(num_clients * float(fl["malicious_ratio"])))
    target_class = int(fl["target_class"])
    num_classes = int(cfg["model"]["num_classes"])
    lr = float(cfg["model"]["lr"])

    full_train = load_dataset(cfg, train=True)
    val_dataset = None
    train_for_clients = full_train
    if defense == "fang":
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

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    normal_path = ckpt_dir / "normal_global_model.pth"
    malicious_path = ckpt_dir / f"malicious_model_target_{target_class}.pth"
    if not normal_path.exists():
        raise FileNotFoundError(f"Missing normal checkpoint: {normal_path}")
    if not malicious_path.exists():
        raise FileNotFoundError(f"Missing malicious checkpoint: {malicious_path}")

    global_model = load_resnet50_frozen(num_classes, device)
    global_model.load_state_dict(load_state_dict(normal_path, device))
    malicious_state = load_state_dict(malicious_path, device)
    init_cos, init_l2 = compute_model_discrepancy(global_model.state_dict(), malicious_state)

    use_alignment = defense in {"multikrum", "fang"} or bool(
        fl.get("use_gradient_alignment_for_none", False)
    )
    server = Server(
        global_model,
        lr,
        device,
        defense=defense,
        num_malicious=num_malicious,
        val_dataset=val_dataset,
    )
    benign_clients = [
        Client(load_resnet50_frozen(num_classes, device), ds, int(fl["batch_size"]), lr, device)
        for ds in clients_data[: num_clients - num_malicious]
    ]
    malicious_clients = [
        MaliciousModelClient(
            global_model,
            malicious_path,
            lr,
            device,
            use_gradient_alignment=use_alignment,
        )
        for _ in range(num_malicious)
    ]
    clients = benign_clients + malicious_clients

    poisoning_epochs = int(fl.get("poisoning_epochs", fl.get("poisoning_rounds", 1)))
    batches_per_epoch = max(1, len(clients_data[0]) // int(fl["batch_size"]))
    max_batches = fl.get("max_batches_per_epoch")
    if max_batches is not None:
        batches_per_epoch = min(batches_per_epoch, int(max_batches))

    log_dir = make_dir(Path(cfg["paths"]["output_dir"]) / f"poisoning_{defense}")
    log_path = log_dir / "poisoning_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "comm_rounds",
                "init_cos_sim",
                "init_dist_l2",
                "final_cos_sim",
                "final_dist_l2",
                "malicious_selected_avg",
                "elapsed_sec",
            ]
        )

        for epoch in range(1, poisoning_epochs + 1):
            t0 = time.time()
            mal_selected_total = 0
            for _ in range(batches_per_epoch):
                grads, bn = [], []
                for client in clients:
                    client.set_model(server.get_model())
                    if isinstance(client, MaliciousModelClient):
                        benign_batch = benign_clients[0].next_batch() if benign_clients else None
                        g, b, _ = client.compute_attack_grads(benign_batch=benign_batch)
                    else:
                        g, b, _ = client.train_one_batch()
                    grads.append(g)
                    bn.append(b)
                selected = server.aggregate_and_update(grads, bn)
                mal_selected_total += sum(1 for i in selected if i >= num_clients - num_malicious)

            elapsed = time.time() - t0
            fin_cos, fin_l2 = compute_model_discrepancy(server.get_model(), malicious_state)
            mal_avg = mal_selected_total / max(1, batches_per_epoch)
            print(
                f"[poisoning:{defense}] epoch={epoch}/{poisoning_epochs} rounds={batches_per_epoch} "
                f"Sim_cos={fin_cos:.4f} Dist_L2={fin_l2:.6f} mal_selected_avg={mal_avg:.2f} "
                f"time={elapsed:.2f}s"
            )
            writer.writerow(
                [
                    epoch,
                    batches_per_epoch,
                    f"{init_cos:.6f}",
                    f"{init_l2:.6f}",
                    f"{fin_cos:.6f}",
                    f"{fin_l2:.6f}",
                    f"{mal_avg:.4f}",
                    f"{elapsed:.2f}",
                ]
            )
            epoch_path = ckpt_dir / f"poisoned_global_{defense}_epoch_{epoch}.pth"
            save_state_dict(server.get_model(), epoch_path)

    poisoned_path = ckpt_dir / f"poisoned_global_{defense}.pth"
    save_state_dict(server.get_model(), poisoned_path)
    return normal_path, poisoned_path
