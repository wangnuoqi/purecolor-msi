from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


DEFAULT_ROOT = Path(r"D:\nuoqi\Pure-Color\20260624_msiawb")
DEFAULT_MSI_DIR = DEFAULT_ROOT / "msi_input"
DEFAULT_LABEL_DIR = DEFAULT_ROOT / "rgb_wp"
DEFAULT_PURE_SOURCE_DIR = Path(r"D:\nuoqi\Pure-Color\MSI-Feature\MSI-raw\Data\pure color")
DEFAULT_MODEL_DIR = DEFAULT_ROOT / "model_all" / "model_baseline"
DEFAULT_LOG_DIR = DEFAULT_ROOT / "log_dir" / "baselinelog"


@dataclass(frozen=True)
class SamplePair:
    stem: str
    msi_path: Path
    label_path: Path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_pure_pairs(source_dir: Path, msi_dir: Path, label_dir: Path) -> list[SamplePair]:
    pairs: list[SamplePair] = []
    for source_path in sorted(source_dir.glob("*.npy")):
        msi_path = msi_dir / source_path.name
        label_path = label_dir / source_path.name
        if not msi_path.exists():
            raise FileNotFoundError(f"Missing MSI input: {msi_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label: {label_path}")
        pairs.append(SamplePair(stem=source_path.stem, msi_path=msi_path, label_path=label_path))
    return pairs


def normalize_msi_and_mask(
    msi: np.ndarray,
    sensor_max: float,
    min_norm: float,
    max_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    msi_norm = msi.astype(np.float32) / sensor_max
    valid_mask = np.all((msi_norm >= min_norm) & (msi_norm <= max_norm), axis=-1, keepdims=True)
    return msi_norm, valid_mask.astype(np.float32)


class MsiWhitePointDataset(Dataset):
    def __init__(
        self,
        pairs: list[SamplePair],
        sensor_max: float,
        min_norm: float,
        max_norm: float,
        is_train: bool = False,
    ) -> None:
        self.pairs = pairs
        self.sensor_max = sensor_max
        self.min_norm = min_norm
        self.max_norm = max_norm
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        pair = self.pairs[index]
        msi = np.load(pair.msi_path, mmap_mode="r")
        label = np.load(pair.label_path, mmap_mode="r").astype(np.float32)
        msi_norm, valid_mask = normalize_msi_and_mask(
            msi,
            sensor_max=self.sensor_max,
            min_norm=self.min_norm,
            max_norm=self.max_norm,
        )
        if self.is_train:
            if random.random() < 0.5:
                msi_norm = np.flip(msi_norm, axis=1).copy()
                valid_mask = np.flip(valid_mask, axis=1).copy()
            if random.random() < 0.5:
                msi_norm = np.flip(msi_norm, axis=0).copy()
                valid_mask = np.flip(valid_mask, axis=0).copy()
        msi_norm = torch.from_numpy(msi_norm.transpose(2, 0, 1))
        valid_mask = torch.from_numpy(valid_mask.transpose(2, 0, 1))
        label = torch.from_numpy(label)
        return msi_norm, valid_mask, label, pair.stem


def collate_batch(batch):
    images, masks, labels, stems = zip(*batch)
    return torch.stack(images), torch.stack(masks), torch.stack(labels), list(stems)


class SpectralDecouplingLayer(nn.Module):
    def __init__(self, in_channels: int = 9, hidden_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IntensityGuidedExtremes(nn.Module):
    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(3.0))
        self.bias = nn.Parameter(torch.tensor(-1.0))
        self.feature_channels = feature_channels

    def forward(self, feat: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = feat.shape
        flat_feat = feat.view(b, c, -1)
        flat_mask = valid_mask.view(b, 1, -1)
        denom = flat_mask.sum(dim=2, keepdim=True).clamp_min(1.0)

        mean_vec = (flat_feat * flat_mask).sum(dim=2, keepdim=True) / denom
        proj = (flat_feat * mean_vec).sum(dim=1, keepdim=True) / max(self.feature_channels ** 0.5, 1.0)
        proj_mean = (proj * flat_mask).sum(dim=2, keepdim=True) / denom
        deviation = torch.abs(proj - proj_mean)
        dev_mean = (deviation * flat_mask).sum(dim=2, keepdim=True) / denom
        dev_var = (((deviation - dev_mean) ** 2) * flat_mask).sum(dim=2, keepdim=True) / denom
        dev_std = torch.sqrt(dev_var.clamp_min(1e-8))

        logits = (deviation - dev_mean) / dev_std.clamp_min(1e-6)
        weights = torch.sigmoid(self.logit_scale * logits + self.bias) * flat_mask
        return weights.view(b, 1, h, w), mean_vec


class WeightedCovariancePooling(nn.Module):
    def forward(self, feat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        flat_feat = feat.view(b, c, -1)
        flat_weights = weights.view(b, 1, -1)
        weight_sum = flat_weights.sum(dim=2, keepdim=True).clamp_min(1e-6)
        norm_weights = flat_weights / weight_sum

        mean = (flat_feat * norm_weights).sum(dim=2, keepdim=True)
        centered = flat_feat - mean
        weighted = centered * norm_weights
        cov = torch.bmm(weighted, centered.transpose(1, 2))

        eye = torch.eye(c, device=feat.device, dtype=feat.dtype).unsqueeze(0)
        cov = cov + 1e-5 * eye
        return cov


class IlluminantRegressor(nn.Module):
    def __init__(self, feature_channels: int, out_channels: int = 3) -> None:
        super().__init__()
        self.cov_feature_dim = feature_channels * (feature_channels + 1) // 2
        self.mean_feature_dim = feature_channels
        self.in_feature_dim = self.cov_feature_dim + self.mean_feature_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.in_feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_channels),
        )

    @staticmethod
    def flatten_upper_triangular(cov: torch.Tensor) -> torch.Tensor:
        c = cov.size(1)
        tri_idx = torch.triu_indices(c, c, device=cov.device)
        return cov[:, tri_idx[0], tri_idx[1]]

    def forward(self, cov: torch.Tensor, mean_vec: torch.Tensor) -> torch.Tensor:
        flat_cov = self.flatten_upper_triangular(cov)
        flat_mean = mean_vec.squeeze(-1)
        flat = torch.cat([flat_cov, flat_mean], dim=1)
        raw = self.mlp(flat)
        positive = torch.nn.functional.softplus(raw) + 1e-6
        return positive / positive.norm(dim=1, keepdim=True).clamp_min(1e-8)


class IntensityGuidedCovarianceNetwork(nn.Module):
    def __init__(self, in_channels: int = 9, hidden_channels: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        self.spectral = SpectralDecouplingLayer(in_channels=in_channels, hidden_channels=hidden_channels)
        self.cov_pool = WeightedCovariancePooling()
        self.regressor = IlluminantRegressor(feature_channels=hidden_channels, out_channels=out_channels)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        masked_input = x * valid_mask
        feat = self.spectral(masked_input)
        flat_feat = feat.view(feat.size(0), feat.size(1), -1)
        flat_mask = valid_mask.view(valid_mask.size(0), 1, -1)
        denom = flat_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        mean_vec = (flat_feat * flat_mask).sum(dim=2, keepdim=True) / denom
        weight_map = valid_mask
        cov = self.cov_pool(feat, weight_map)
        pred = self.regressor(cov, mean_vec)
        return pred, weight_map


def angular_error_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)
    target_n = target / target.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cos = (pred_n * target_n).sum(dim=1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos))


def angular_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)
    target_n = target / target.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cos = (pred_n * target_n).sum(dim=1).clamp(-1.0, 1.0)
    return (1.0 - cos).mean()


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=min_lr,
    )


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for images, masks, labels, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        pred, _ = model(images, masks)
        loss = angular_loss(pred, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)
    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    errors = []
    for images, masks, labels, _ in loader:
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        pred, _ = model(images, masks)
        loss = angular_loss(pred, labels)
        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)
        errors.extend(angular_error_deg(pred, labels).cpu().tolist())
    mean_loss = total_loss / max(total_count, 1)
    mean_ang = float(np.mean(errors)) if errors else float("nan")
    median_ang = float(np.median(errors)) if errors else float("nan")
    return mean_loss, mean_ang, median_ang


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Intensity-Guided Covariance Network for MSI white-point estimation.")
    parser.add_argument("--msi-dir", type=Path, default=DEFAULT_MSI_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--pure-source-dir", type=Path, default=DEFAULT_PURE_SOURCE_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--min-norm", type=float, default=0.02)
    parser.add_argument("--max-norm", type=float, default=0.98)
    parser.add_argument("--sensor-max", type=float, default=16383.0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pairs = build_pure_pairs(args.pure_source_dir, args.msi_dir, args.label_dir)
    indices = np.arange(len(pairs))
    kfold = KFold(n_splits=3, shuffle=True, random_state=args.seed)
    splits = list(kfold.split(indices))
    train_idx, val_idx = splits[args.fold]

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]

    train_dataset = MsiWhitePointDataset(
        train_pairs,
        sensor_max=args.sensor_max,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        is_train=True,
    )
    val_dataset = MsiWhitePointDataset(
        val_pairs,
        sensor_max=args.sensor_max,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )

    model = IntensityGuidedCovarianceNetwork(
        in_channels=9,
        hidden_channels=args.hidden_channels,
        out_channels=3,
    )
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = build_lr_scheduler(optimizer, epochs=args.epochs)

    run_name = f"igcn_fold{args.fold}_hid{args.hidden_channels}_seed{args.seed}"
    writer = SummaryWriter(log_dir=str(args.log_dir / run_name))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.model_dir / f"{run_name}_best.pt"

    best_val = float("inf")
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_mean_ang, val_median_ang = evaluate(model, val_loader, device)
        scheduler.step()

        writer.add_scalar("loss/train_deg", train_loss, epoch)
        writer.add_scalar("loss/val_deg", val_loss, epoch)
        writer.add_scalar("angular/val_mean_deg", val_mean_ang, epoch)
        writer.add_scalar("angular/val_median_deg", val_median_ang, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        if val_mean_ang < best_val:
            best_val = val_mean_ang
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_mean_ang": val_mean_ang,
                    "val_median_ang": val_median_ang,
                },
                best_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_loss_deg={train_loss:.6f} "
            f"val_loss_deg={val_loss:.6f} "
            f"val_mean_ang={val_mean_ang:.4f} "
            f"val_median_ang={val_median_ang:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.8f}"
        )

    writer.close()
    print(f"best_model={best_path}")
    print(f"tensorboard_logdir={args.log_dir / run_name}")


if __name__ == "__main__":
    main()
