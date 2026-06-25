from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

from .data import get_cifar100, make_loader, sample_iid_clients, sample_without_target, choose_target_indices
from .models import load_resnet50_frozen
from .utils import load_state_dict, save_state_dict

TensorDict = Dict[str, torch.Tensor]


class Client:
    def __init__(self, model: nn.Module, dataset, batch_size: int, lr: float, device: torch.device):
        self.model = copy.deepcopy(model).to(device)
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.device = device
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        self.iterator = iter(self.loader)
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)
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
        grads = {n: p.grad.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad and p.grad is not None}
        bn_data = get_bn_data(self.model)
        return grads, bn_data, float(loss.item())


class MaliciousModelClient:
    def __init__(self, global_model: nn.Module, malicious_model_path: str | Path, lr: float, device: torch.device):
        self.global_model = copy.deepcopy(global_model).to(device)
        self.malicious_model = load_resnet50_frozen(num_classes=global_model.fc.out_features, device=device)
        self.malicious_model.load_state_dict(load_state_dict(malicious_model_path, device), strict=True)
        self.lr = float(lr)
        self.device = device
        self.prev_global_state = None
        self.criterion = nn.CrossEntropyLoss()

    def set_model(self, state: TensorDict) -> None:
        self.global_model.load_state_dict(state)

    def compute_attack_grads(self, benign_batch=None, gamma_steps: int = 8) -> Tuple[TensorDict, list, float]:
        current = self.global_model.state_dict()
        malicious = self.malicious_model.state_dict()
        poison = {name: current[name] - malicious[name] for name in ["fc.weight", "fc.bias"]}

        if self.prev_global_state is None or benign_batch is None:
            self.prev_global_state = copy.deepcopy(current)
            return poison, get_bn_data(self.global_model), 0.0

        benign = self._compute_benign_grad(benign_batch)
        previous_aggregate = {name: (self.prev_global_state[name] - current[name]) / self.lr for name in ["fc.weight", "fc.bias"]}
        unit_poison = {name: tensor / (torch.norm(tensor) + 1e-8) for name, tensor in poison.items()}
        gamma = torch.tensor(100.0, device=self.device, requires_grad=True)
        beta = torch.tensor(1.0, device=self.device, requires_grad=True)
        for _ in range(gamma_steps):
            loss = sum(torch.norm(gamma * unit_poison[name] + beta * benign[name] - previous_aggregate[name]) ** 2 for name in ["fc.weight", "fc.bias"])
            loss.backward()
            with torch.no_grad():
                gamma -= 0.05 * gamma.grad
                beta -= 0.05 * beta.grad
                gamma.clamp_(0.0, 500.0)
                beta.clamp_(0.1, 10.0)
                gamma.grad.zero_()
                beta.grad.zero_()
        crafted = {name: gamma.item() * unit_poison[name] + beta.item() * benign[name] for name in ["fc.weight", "fc.bias"]}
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
        return {n: p.grad.detach().clone() for n, p in self.global_model.named_parameters() if p.requires_grad and p.grad is not None}


def get_bn_data(model: nn.Module) -> list:
    return [
        {"running_mean": m.running_mean.detach().clone(), "running_var": m.running_var.detach().clone()}
        for m in model.modules() if isinstance(m, nn.BatchNorm2d)
    ]


class Server:
    def __init__(self, model: nn.Module, lr: float, device: torch.device, defense: str = "none", num_malicious: int = 0, val_dataset=None):
        self.model = model.to(device)
        self.lr = float(lr)
        self.device = device
        self.defense = defense
        self.num_malicious = int(num_malicious)
        self.val_dataset = val_dataset
        self.param_names = ["fc.weight", "fc.bias"]

    def get_model(self) -> TensorDict:
        return self.model.state_dict()

    def aggregate_and_update(self, gradients: List[TensorDict], bn_data_list: list) -> None:
        if self.defense == "none":
            aggregate = self._mean_grad(gradients)
        elif self.defense == "multikrum":
            aggregate = self._multi_krum(gradients)
        elif self.defense == "fang":
            aggregate = self._fang_leave_one_out(gradients)
        else:
            raise ValueError(f"Unsupported defense: {self.defense}")
        self._update_bn(bn_data_list)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in aggregate:
                    param -= self.lr * aggregate[name]

    def _mean_grad(self, gradients: List[TensorDict]) -> TensorDict:
        avg = {}
        for name in self.param_names:
            values = [g[name] for g in gradients if name in g]
            avg[name] = torch.stack(values).mean(dim=0)
        return avg

    def _multi_krum(self, gradients: List[TensorDict]) -> TensorDict:
        n = len(gradients)
        f = self.num_malicious
        remaining = list(range(n))
        selected = []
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
        print(f"[Multi-Krum] selected clients: {selected}")
        return self._mean_grad([gradients[i] for i in selected])

    def _grad_distance(self, g1: TensorDict, g2: TensorDict) -> float:
        total = 0.0
        for name in self.param_names:
            if name in g1 and name in g2:
                total += float(torch.norm(g1[name] - g2[name]) ** 2)
        return total

    def _fang_leave_one_out(self, gradients: List[TensorDict]) -> TensorDict:
        if self.val_dataset is None:
            print("[Fang] no validation set provided; falling back to mean aggregation")
            return self._mean_grad(gradients)
        val_loader = DataLoader(self.val_dataset, batch_size=128, shuffle=False, num_workers=0)
        base_state = copy.deepcopy(self.model.state_dict())
        base_grad = self._mean_grad(gradients)
        acc_a, loss_a = self._eval_after_step(base_state, base_grad, val_loader)
        scores = []
        for i in range(len(gradients)):
            sub_grad = self._mean_grad(gradients[:i] + gradients[i + 1:])
            acc_b, loss_b = self._eval_after_step(base_state, sub_grad, val_loader)
            scores.append((acc_a - acc_b, loss_a - loss_b))
        acc = np.array([s[0] for s in scores])
        loss = np.array([s[1] for s in scores])
        acc_norm = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
        loss_norm = (loss - loss.min()) / (loss.max() - loss.min() + 1e-8)
        ranking = acc_norm - loss_norm
        keep = np.argsort(ranking)[::-1][:len(gradients) - self.num_malicious].tolist()
        print(f"[Fang] selected clients: {keep}")
        self.model.load_state_dict(base_state)
        return self._mean_grad([gradients[i] for i in keep])

    def _eval_after_step(self, state: TensorDict, grad: TensorDict, loader: DataLoader) -> tuple[float, float]:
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
                pred = outputs.argmax(dim=1)
                total += labels.size(0)
                correct += (pred == labels).sum().item()
                loss_sum += loss.item() * labels.size(0)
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


def train_normal_fedsgd(cfg: dict, device: torch.device) -> Path:
    seed = cfg["seed"]
    data_root = cfg["paths"]["data_root"]
    image_size = cfg["model"]["image_size"]
    fl = cfg["federated"]
    dataset = get_cifar100(data_root, image_size, train=True)
    clients_data = sample_iid_clients(dataset, fl["num_clients"], fl["client_dataset_size"], seed)
    global_model = load_resnet50_frozen(cfg["model"]["num_classes"], device)
    server = Server(global_model, cfg["model"]["lr"], device)
    clients = [Client(load_resnet50_frozen(cfg["model"]["num_classes"], device), ds, fl["batch_size"], cfg["model"]["lr"], device) for ds in clients_data]
    batches = max(1, len(clients_data[0]) // fl["batch_size"])
    for epoch in range(fl["normal_epochs"]):
        for _ in range(batches):
            grads, bn = [], []
            for client in clients:
                client.set_model(server.get_model())
                g, b, _ = client.train_one_batch()
                grads.append(g)
                bn.append(b)
            server.aggregate_and_update(grads, bn)
        print(f"[normal] epoch {epoch + 1} finished")
    out = Path(cfg["paths"]["checkpoint_dir"]) / "normal_global_model.pth"
    save_state_dict(server.get_model(), out)
    return out


def train_malicious_model(cfg: dict, device: torch.device) -> Path:
    data_root = cfg["paths"]["data_root"]
    image_size = cfg["model"]["image_size"]
    target = cfg["federated"]["target_class"]
    mcfg = cfg["malicious_model"]
    dataset = get_cifar100(data_root, image_size, train=True)
    no_target = sample_without_target(dataset, target, mcfg["dataset_size"], cfg["seed"])
    loader = make_loader(no_target, mcfg["batch_size"], shuffle=True)
    model = load_resnet50_frozen(cfg["model"]["num_classes"], device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=mcfg["lr"])
    for epoch in range(mcfg["epochs"]):
        running = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"[malicious] epoch={epoch + 1} loss={running / max(1, len(loader)):.6f}")
    out = Path(cfg["paths"]["checkpoint_dir"]) / f"malicious_model_target_{target}.pth"
    save_state_dict(model.state_dict(), out)
    return out


def run_poisoning(cfg: dict, device: torch.device, defense: str) -> tuple[Path, Path]:
    fl = cfg["federated"]
    num_clients = int(fl["num_clients"])
    num_malicious = max(1, int(num_clients * float(fl["malicious_ratio"])))
    dataset = get_cifar100(cfg["paths"]["data_root"], cfg["model"]["image_size"], train=True)
    val_dataset = None
    if defense == "fang":
        val_size = int(cfg.get("robust_aggregation", {}).get("fang_val_size", 100))
        _, val_dataset = random_split(dataset, [len(dataset) - val_size, val_size], generator=torch.Generator().manual_seed(cfg["seed"]))
    clients_data = sample_iid_clients(dataset, num_clients, fl["client_dataset_size"], cfg["seed"])

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    normal_path = ckpt_dir / "normal_global_model.pth"
    malicious_path = ckpt_dir / f"malicious_model_target_{fl['target_class']}.pth"
    if not normal_path.exists():
        raise FileNotFoundError(f"Missing normal checkpoint: {normal_path}")
    if not malicious_path.exists():
        raise FileNotFoundError(f"Missing malicious checkpoint: {malicious_path}")

    global_model = load_resnet50_frozen(cfg["model"]["num_classes"], device)
    global_model.load_state_dict(load_state_dict(normal_path, device))
    server = Server(global_model, cfg["model"]["lr"], device, defense=defense, num_malicious=num_malicious, val_dataset=val_dataset)
    benign_clients = [Client(load_resnet50_frozen(cfg["model"]["num_classes"], device), ds, fl["batch_size"], cfg["model"]["lr"], device) for ds in clients_data[:num_clients - num_malicious]]
    malicious_clients = [MaliciousModelClient(global_model, malicious_path, cfg["model"]["lr"], device) for _ in range(num_malicious)]
    clients = benign_clients + malicious_clients

    for round_id in range(int(fl["poisoning_rounds"])):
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
        server.aggregate_and_update(grads, bn)
        print(f"[poisoning:{defense}] round {round_id + 1} finished")

    poisoned_path = ckpt_dir / f"poisoned_global_{defense}.pth"
    save_state_dict(server.get_model(), poisoned_path)
    return normal_path, poisoned_path
