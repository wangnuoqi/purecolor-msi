from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


DEFAULT_ROOT = Path("/mnt/d/nuoqi/Pure-Color/20260624_msiawb")
DEFAULT_MSI_DIR = DEFAULT_ROOT / "msi_input"
DEFAULT_LABEL_DIR = DEFAULT_ROOT / "rgb_wp"
DEFAULT_PURE_SOURCE_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-Feature/MSI-raw/Data/pure color")
DEFAULT_MODEL_DIR = DEFAULT_ROOT / "model"
DEFAULT_LOG_DIR = DEFAULT_ROOT / "tensorboard"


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


def extract_valid_patch_features(
    msi: np.ndarray,
    patch_size: int,
    min_norm: float,
    max_norm: float,
    sensor_max: float,
    min_valid_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width, channels = msi.shape
    cropped_h = height - (height % patch_size)
    cropped_w = width - (width % patch_size)
    cropped = msi[:cropped_h, :cropped_w, :].astype(np.float32) / sensor_max
    reshaped = cropped.reshape(
        cropped_h // patch_size,
        patch_size,
        cropped_w // patch_size,
        patch_size,
        channels,
    )
    valid_mask = np.all((reshaped >= min_norm) & (reshaped <= max_norm), axis=-1)
    valid_counts = valid_mask.sum(axis=(1, 3)).reshape(-1)
    means = reshaped.mean(axis=(1, 3)).reshape(-1, channels)

    patch_area = patch_size * patch_size
    keep = valid_counts >= math.ceil(patch_area * min_valid_ratio)
    if not np.any(keep):
        keep = np.ones_like(valid_counts, dtype=bool)
    return means[keep], valid_counts[keep]


class PatchWhitePointDataset(Dataset):
    def __init__(
        self,
        pairs: list[SamplePair],
        patch_size: int,
        min_norm: float,
        max_norm: float,
        sensor_max: float,
        min_valid_ratio: float,
    ) -> None:
        self.samples = []
        for pair in pairs:
            msi = np.load(pair.msi_path)
            label = np.load(pair.label_path).astype(np.float32)
            features, _ = extract_valid_patch_features(
                msi,
                patch_size=patch_size,
                min_norm=min_norm,
                max_norm=max_norm,
                sensor_max=sensor_max,
                min_valid_ratio=min_valid_ratio,
            )
            self.samples.append(
                (
                    torch.from_numpy(features.astype(np.float32)),
                    torch.from_numpy(label.astype(np.float32)),
                    pair.stem,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def collate_patch_batch(batch):
    features, labels, stems = zip(*batch)
    return list(features), torch.stack(labels), list(stems)


class PatchWhitePointMLP(nn.Module):
    def __init__(self, in_channels: int = 9, hidden_dim: int = 64) -> None:
        super().__init__()
        self.patch_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, patch_features_list: list[torch.Tensor]) -> torch.Tensor:
        outputs = []
        for patch_features in patch_features_list:
            encoded = self.patch_encoder(patch_features)
            pooled = encoded.mean(dim=0)
            outputs.append(self.head(pooled))
        logits = torch.stack(outputs, dim=0)
        return torch.softmax(logits, dim=1)


def angular_error_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)
    target_n = target / target.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cos = (pred_n * target_n).sum(dim=1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos))


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for patch_features_list, labels, _ in loader:
        patch_features_list = [x.to(device) for x in patch_features_list]
        labels = labels.to(device)
        optimizer.zero_grad()
        pred = model(patch_features_list)
        loss = torch.mean((pred - labels) ** 2)
        loss.backward()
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
    for patch_features_list, labels, _ in loader:
        patch_features_list = [x.to(device) for x in patch_features_list]
        labels = labels.to(device)
        pred = model(patch_features_list)
        loss = torch.mean((pred - labels) ** 2)
        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)
        errors.extend(angular_error_deg(pred, labels).cpu().tolist())
    mean_loss = total_loss / max(total_count, 1)
    mean_ang = float(np.mean(errors)) if errors else float("nan")
    median_ang = float(np.median(errors)) if errors else float("nan")
    return mean_loss, mean_ang, median_ang


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a patch-based MSI white-point estimator.")
    parser.add_argument("--msi-dir", type=Path, default=DEFAULT_MSI_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--pure-source-dir", type=Path, default=DEFAULT_PURE_SOURCE_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--min-norm", type=float, default=0.02)
    parser.add_argument("--max-norm", type=float, default=0.98)
    parser.add_argument("--sensor-max", type=float, default=16383.0)
    parser.add_argument("--min-valid-ratio", type=float, default=0.25)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = build_pure_pairs(args.pure_source_dir, args.msi_dir, args.label_dir)
    indices = np.arange(len(pairs))
    kfold = KFold(n_splits=3, shuffle=True, random_state=args.seed)
    splits = list(kfold.split(indices))
    train_idx, val_idx = splits[args.fold]

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]

    train_dataset = PatchWhitePointDataset(
        train_pairs,
        patch_size=args.patch_size,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        sensor_max=args.sensor_max,
        min_valid_ratio=args.min_valid_ratio,
    )
    val_dataset = PatchWhitePointDataset(
        val_pairs,
        patch_size=args.patch_size,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        sensor_max=args.sensor_max,
        min_valid_ratio=args.min_valid_ratio,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_patch_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_patch_batch,
    )

    model = PatchWhitePointMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_name = f"patch_msi_fold{args.fold}_patch{args.patch_size}_seed{args.seed}"
    writer = SummaryWriter(log_dir=str(args.log_dir / run_name))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.model_dir / f"{run_name}_best.pt"

    best_val = float("inf")
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_mean_ang, val_median_ang = evaluate(model, val_loader, device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("angular/val_mean_deg", val_mean_ang, epoch)
        writer.add_scalar("angular/val_median_deg", val_median_ang, epoch)

        if val_loss < best_val:
            best_val = val_loss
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
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"val_mean_ang={val_mean_ang:.4f} "
            f"val_median_ang={val_median_ang:.4f}"
        )

    writer.close()
    print(f"best_model={best_path}")
    print(f"tensorboard_logdir={args.log_dir / run_name}")


if __name__ == "__main__":
    main()
