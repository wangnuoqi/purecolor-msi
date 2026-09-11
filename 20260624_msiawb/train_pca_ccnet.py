from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import train_intensity_guided_covariance_network_baseline as tigcn


DEFAULT_ROOT = Path(r"D:\nuoqi\Pure-Color\20260624_msiawb")
DEFAULT_MSI_DIR = DEFAULT_ROOT / "msi_input"
DEFAULT_LABEL_DIR = DEFAULT_ROOT / "rgb_wp"
DEFAULT_PURE_SOURCE_DIR = Path(r"D:\nuoqi\Pure-Color\MSI-Feature\MSI-raw\Data\pure color")
DEFAULT_MODEL_DIR = DEFAULT_ROOT / "model_all" / "model-pca-ccnet"
DEFAULT_LOG_DIR = DEFAULT_ROOT / "log_dir" / "pca-ccnet"


def build_kfold_split(num_samples: int, n_splits: int, fold: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n_splits <= 1:
        raise ValueError(f"n_splits must be > 1, got {n_splits}")
    if not 0 <= fold < n_splits:
        raise ValueError(f"fold must be in [0, {n_splits - 1}], got {fold}")
    if num_samples < n_splits:
        raise ValueError(f"num_samples={num_samples} is smaller than n_splits={n_splits}")

    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    folds = np.array_split(indices, n_splits)
    val_idx = np.sort(folds[fold])
    train_idx = np.sort(np.concatenate([folds[i] for i in range(n_splits) if i != fold]))
    return train_idx, val_idx


class PcaColorConstancyExtractor(nn.Module):
    def __init__(self, selection_ratio: float = 0.035, eps: float = 1e-8) -> None:
        super().__init__()
        self.selection_ratio = selection_ratio
        self.eps = eps

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape
        vectors: list[torch.Tensor] = []
        flat_images = x.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
        flat_masks = valid_mask.reshape(batch_size, -1) > 0.5

        for batch_idx in range(batch_size):
            pixels = flat_images[batch_idx][flat_masks[batch_idx]]
            if pixels.numel() == 0:
                fallback = torch.full((channels,), 1.0 / max(channels ** 0.5, 1.0), device=x.device, dtype=x.dtype)
                vectors.append(fallback)
                continue

            mean_vec = pixels.mean(dim=0)
            mean_norm = mean_vec / mean_vec.norm().clamp_min(self.eps)

            num_pixels = pixels.size(0)
            num_selected = max(1, int(num_pixels * self.selection_ratio))
            num_selected = min(num_selected, max(1, num_pixels // 2))
            if num_selected == 0:
                vectors.append(mean_norm)
                continue

            projection_distance = pixels @ mean_norm
            sorted_index = torch.argsort(projection_distance)
            selected_index = torch.cat(
                [
                    sorted_index[:num_selected],
                    sorted_index[-num_selected:],
                ]
            ).unique(sorted=False)
            selected_pixels = pixels[selected_index]

            if selected_pixels.size(0) < 2:
                principal = mean_norm
            else:
                centered = selected_pixels - selected_pixels.mean(dim=0, keepdim=True)
                covariance = centered.transpose(0, 1) @ centered / max(selected_pixels.size(0) - 1, 1)
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                principal = eigenvectors[:, torch.argmax(eigenvalues)]

            if torch.dot(principal, mean_norm) < 0:
                principal = -principal
            principal = principal / principal.norm().clamp_min(self.eps)
            vectors.append(principal)

        return torch.stack(vectors, dim=0)


class SpectralPriorHead(nn.Module):
    def __init__(self, in_channels: int = 9, hidden_channels: int = 60, out_channels: int = 3) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.Sigmoid(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.Sigmoid(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.Sigmoid(),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred = self.mlp(x)
        return pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)


class PcaCcNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 9,
        hidden_channels: int = 60,
        out_channels: int = 3,
        selection_ratio: float = 0.035,
    ) -> None:
        super().__init__()
        self.extractor = PcaColorConstancyExtractor(selection_ratio=selection_ratio)
        self.head = SpectralPriorHead(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            pca_illuminant = self.extractor(x, valid_mask)
        pred = self.head(pca_illuminant)
        return pred, pca_illuminant


def angular_error_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return tigcn.angular_error_deg(pred, target)


def angular_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = pred / pred.norm(dim=1, keepdim=True).clamp_min(1e-8)
    target_n = target / target.norm(dim=1, keepdim=True).clamp_min(1e-8)
    cos = (pred_n * target_n).sum(dim=1).clamp(-1.0, 1.0)
    return (1.0 - cos).mean()


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_ang = 0.0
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
        total_ang += angular_error_deg(pred.detach(), labels).sum().item()
        total_count += labels.size(0)

    mean_loss = total_loss / max(total_count, 1)
    mean_ang = total_ang / max(total_count, 1)
    return mean_loss, mean_ang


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
    parser = argparse.ArgumentParser(description="Train the PCA-CC Net for MSI white-point estimation.")
    parser.add_argument("--msi-dir", type=Path, default=DEFAULT_MSI_DIR)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--pure-source-dir", type=Path, default=DEFAULT_PURE_SOURCE_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train-batch-per-gpu", type=int, default=12)
    parser.add_argument("--test-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--step-size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--hidden-channels", type=int, default=60)
    parser.add_argument("--selection-ratio", type=float, default=0.035)
    parser.add_argument("--min-norm", type=float, default=0.02)
    parser.add_argument("--max-norm", type=float, default=0.98)
    parser.add_argument("--sensor-max", type=float, default=16383.0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--num-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-workers", type=int, default=12)
    parser.add_argument("--test-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tigcn.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() and args.device.startswith("cuda") else 0
    train_batch_size = args.train_batch_per_gpu * max(1, visible_gpus)

    pairs = tigcn.build_pure_pairs(args.pure_source_dir, args.msi_dir, args.label_dir)
    train_idx, val_idx = build_kfold_split(
        num_samples=len(pairs),
        n_splits=args.num_folds,
        fold=args.fold,
        seed=args.seed,
    )

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]

    train_dataset = tigcn.MsiWhitePointDataset(
        train_pairs,
        sensor_max=args.sensor_max,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        is_train=True,
    )
    val_dataset = tigcn.MsiWhitePointDataset(
        val_pairs,
        sensor_max=args.sensor_max,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=args.train_workers,
        collate_fn=tigcn.collate_batch,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.test_batch,
        shuffle=False,
        num_workers=args.test_workers,
        collate_fn=tigcn.collate_batch,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = PcaCcNet(
        in_channels=9,
        hidden_channels=args.hidden_channels,
        out_channels=3,
        selection_ratio=args.selection_ratio,
    )
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=args.gamma,
    )

    run_name = (
        f"pca_ccnet_fold{args.fold}"
        f"_hid{args.hidden_channels}"
        f"_n{args.selection_ratio:.4f}"
        f"_seed{args.seed}"
    )
    writer = SummaryWriter(log_dir=str(args.log_dir / run_name))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.model_dir / f"{run_name}_best.pt"

    print(
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')} "
        f"visible_gpu_count={visible_gpus} "
        f"train_batch_per_gpu={args.train_batch_per_gpu} "
        f"train_batch_total={train_batch_size} "
        f"test_batch={args.test_batch}"
    )

    best_val = float("inf")
    for epoch in range(args.epochs):
        train_loss, train_mean_ang = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_mean_ang, val_median_ang = evaluate(model, val_loader, device)
        scheduler.step()

        writer.add_scalar("loss/train_cos", train_loss, epoch)
        writer.add_scalar("angular/train_mean_deg", train_mean_ang, epoch)
        writer.add_scalar("loss/val_cos", val_loss, epoch)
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
                    "train_loss": train_loss,
                    "train_mean_ang": train_mean_ang,
                    "val_loss": val_loss,
                    "val_mean_ang": val_mean_ang,
                    "val_median_ang": val_median_ang,
                },
                best_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_ang={train_mean_ang:.4f} "
            f"val_ang={val_mean_ang:.4f} "
            f"val_median_ang={val_median_ang:.4f} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.8f}"
        )

    writer.close()
    print(f"best_model={best_path}")
    print(f"tensorboard_logdir={args.log_dir / run_name}")


if __name__ == "__main__":
    main()
