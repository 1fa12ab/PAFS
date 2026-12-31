from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .models import extract_hierarchical_features
from .utils import make_dir, load_state_dict


class Generator(nn.Module):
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
        self.net = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(1024), self.ResConv(1024), self.ResConv(1024),
            nn.ConvTranspose2d(1024, 512, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(512), self.ResConv(512), self.ResConv(512),
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(256), self.ResConv(256), self.ResConv(256),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(128), self.ResConv(128), self.ResConv(128),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(inplace=True),
            self.ResConv(64), self.ResConv(64), self.ResConv(64),
            nn.Conv2d(64, 3, 1),
            nn.Sigmoid(),
        )
        self._initialize_weights()

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = feature.view(-1, 2048, 7, 7)
        return self.net(feature)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


def load_generator(device: torch.device, checkpoint_path: str | None = None) -> Generator:
    generator = Generator().to(device)
    if checkpoint_path:
        state = load_state_dict(checkpoint_path, device)
        generator.load_state_dict(state)
    generator.eval()
    return generator


def train_generator_hff(
    cfg: dict,
    backbone: nn.Module,
    device: torch.device,
    output_path: str | Path,
) -> Path:
    """Train a demo HFF generator on a small CIFAR100 subset.

    The paper-scale experiments can use ImageNet by replacing the dataset loader.
    This demo intentionally uses a small CIFAR100 subset for a lightweight public release.
    """
    paths = cfg["paths"]
    gcfg = cfg["generator"]
    image_size = cfg["model"]["image_size"]
    transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    dataset = datasets.CIFAR100(root=paths["data_root"], train=True, download=True, transform=transform)
    subset_size = min(len(dataset), cfg["federated"].get("client_dataset_size", 256))
    train_set = Subset(dataset, list(range(subset_size)))
    loader = DataLoader(train_set, batch_size=gcfg["batch_size"], shuffle=True, num_workers=0)

    backbone = backbone.to(device)
    backbone.eval()
    generator = load_generator(device, gcfg.get("pretrained_path"))
    generator.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(generator.parameters(), lr=float(gcfg["lr"]))

    # HFF weighting in Eq. (23), using mean squared error at each stage.
    lambda_h = float(gcfg.get("lambda_h", 0.01))
    # Stage order: maxpool, layer1, layer2, layer3, layer4.
    w1, w2, w3, w4, w5 = map(
        float, gcfg.get("hff_stage_weights", [5.0, 5.0, 5.0, 5.0, 1.0])
    )

    for epoch in range(int(gcfg["epochs"])):
        running = 0.0
        for images, _ in loader:
            images = images.to(device)
            with torch.no_grad():
                real_features = extract_hierarchical_features(backbone, images)
                target_feature = real_features[-1]
            reconstructed = generator(target_feature)
            rec_features = extract_hierarchical_features(backbone, reconstructed)
            pixel_loss = criterion(reconstructed, images)
            hff_loss = sum(
                w_i * criterion(pred, ref.detach())
                for w_i, pred, ref in zip(
                    (w1, w2, w3, w4, w5), rec_features, real_features, strict=True
                )
            )
            loss = pixel_loss + lambda_h * hff_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"[generator] epoch={epoch + 1} loss={running / max(1, len(loader)):.6f}")

    output_path = Path(output_path)
    make_dir(output_path.parent)
    torch.save(generator.state_dict(), output_path)
    return output_path
