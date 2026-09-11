from __future__ import annotations

import argparse
import datetime
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable, desc=None, leave=True):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, **kwargs):
            pass

    def tqdm(iterable, desc=None, leave=True):  # type: ignore
        return _TqdmFallback(iterable, desc=desc, leave=leave)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:  # type: ignore[override]
        def __init__(self, *args, **kwargs):
            pass

        def add_text(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def close(self):
            pass


PROJECT_ROOT = Path(__file__).resolve().parent
REFERENCE_PROJECT_ROOT_CANDIDATES = (
    Path(r"D:\nuoqi\PGSAC\20260706_pcabasednet"),
    Path("/mnt/d/nuoqi/PGSAC/20260706_pcabasednet"),
)
DEFAULT_EXPERIMENT_ROOT = r"D:\nuoqi\Pure-Color\20260707_comp"
DEFAULT_RGB_DIR = r"D:\nuoqi\Pure-Color\20260624_msiawb\rgb_input_resize16"
DEFAULT_MS_DIR = r"D:\nuoqi\Pure-Color\20260624_msiawb\msi_input"
DEFAULT_WP_DIR = r"D:\nuoqi\Pure-Color\20260624_msiawb\rgb_wp"
DEFAULT_TRAIN_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\training.txt"
DEFAULT_VAL_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\val.txt"
DEFAULT_TEST_TXT = r"D:\nuoqi\Pure-Color\20260707_comp\Dataset\test.txt"


def resolve_reference_project_root() -> Path:
    for candidate in REFERENCE_PROJECT_ROOT_CANDIDATES:
        if candidate.exists():
            return candidate
    return REFERENCE_PROJECT_ROOT_CANDIDATES[-1]


REFERENCE_PROJECT_ROOT = resolve_reference_project_root()

if str(REFERENCE_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(REFERENCE_PROJECT_ROOT))

from dataset_rgb16_minmax import PureColorMSIColorConstancyDatasetRGB16MinMax  # noqa: E402
from split_data import collect_sample_paths_from_ids, read_sample_ids_from_txt  # noqa: E402
from twobranch_cc.losses.angular import angular_loss  # noqa: E402
from twobranch_cc.losses.physical import (  # noqa: E402
    cross_illumination_loss,
    multispectral_reconstruction_loss,
    rgb_projection_reconstruction_loss,
)
from twobranch_cc.models.pca_codebook_cc import PCACodebookColorConstancy  # noqa: E402


@dataclass
class TrainingConfig:
    rgb_dir: str = DEFAULT_RGB_DIR
    ms_dir: str = DEFAULT_MS_DIR
    wp_dir: str = DEFAULT_WP_DIR
    train_txt: str = DEFAULT_TRAIN_TXT
    val_txt: str = DEFAULT_VAL_TXT
    test_txt: str = DEFAULT_TEST_TXT
    experiment_root: str = DEFAULT_EXPERIMENT_ROOT
    task_name: str = "pcanetrgb16minmax"
    epochs: int = 400
    batch_size: int = 16
    val_batch_size: int = 16
    num_workers: int = 4
    lr: float = 1e-4
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.1
    resume: bool = False
    device: str = "cuda:0"
    gpu_ids: Sequence[int] = (0, 1, 2, 3)
    seed: int = 42
    patch_size: int = 32
    codebook_size: int = 16
    basis_rank: int = 4
    hidden_channels: int = 32
    unet_base_channels: int = 32
    lambda_ms_recon: float = 1.0
    lambda_rgb_recon: float = 0.2
    lambda_cross: float = 0.5
    lambda_vq: float = 0.1
    train_augment: bool = False


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def radians_to_degrees(value: float) -> float:
    return value * 180.0 / np.pi


def angular_errors_radians(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred / (torch.norm(pred, dim=1, keepdim=True) + eps)
    target = target / (torch.norm(target, dim=1, keepdim=True) + eps)
    cosine = (pred * target).sum(dim=1).clamp(min=-1.0 + eps, max=1.0 - eps)
    return torch.acos(cosine)


def summarize_angular_errors_deg(errors_rad: list[float]) -> Dict[str, float]:
    if not errors_rad:
        return {"mean": 0.0, "median": 0.0, "trimean": 0.0, "best25": 0.0, "worst25": 0.0}
    errors_deg = np.rad2deg(np.asarray(errors_rad, dtype=np.float64))
    sorted_errors = np.sort(errors_deg)
    quarter = max(1, len(sorted_errors) // 4)
    q1 = float(np.percentile(errors_deg, 25))
    median = float(np.median(errors_deg))
    q3 = float(np.percentile(errors_deg, 75))
    trimean = (q1 + 2.0 * median + q3) / 4.0
    return {
        "mean": float(errors_deg.mean()),
        "median": median,
        "trimean": float(trimean),
        "best25": float(sorted_errors[:quarter].mean()),
        "worst25": float(sorted_errors[-quarter:].mean()),
    }


def compute_total_loss(
    outputs,
    rgb: torch.Tensor,
    ms: torch.Tensor,
    illuminant_gt: torch.Tensor,
    lambda_ms_recon: float = 1.0,
    lambda_rgb_recon: float = 0.2,
    lambda_cross: float = 0.5,
    lambda_vq: float = 0.1,
):
    loss_ang = angular_loss(outputs["white_point"], illuminant_gt)
    loss_ms_recon = multispectral_reconstruction_loss(
        illum_map_ms=outputs["illum_map_ms"],
        reflectance_map=outputs["reflectance_map"],
        ms=ms,
    )
    loss_rgb_recon = rgb_projection_reconstruction_loss(
        illum_map_ms=outputs["illum_map_ms"],
        reflectance_map=outputs["reflectance_map"],
        rgb=rgb,
        camera_matrix=outputs["camera_matrix"],
    )
    loss_cross = cross_illumination_loss(
        projected_ms_white_point=outputs["projected_ms_white_point"],
        rgb_white_point=outputs["white_point"],
    )
    loss_vq = outputs["vq_loss"]
    if loss_vq.ndim > 0:
        loss_vq = loss_vq.mean()
    total = (
        loss_ang
        + lambda_ms_recon * loss_ms_recon
        + lambda_rgb_recon * loss_rgb_recon
        + lambda_cross * loss_cross
        + lambda_vq * loss_vq
    )
    return {
        "total": total,
        "angular": loss_ang,
        "ms_recon": loss_ms_recon,
        "rgb_recon": loss_rgb_recon,
        "cross": loss_cross,
        "vq": loss_vq,
    }


def parse_gpu_ids_arg(raw_gpu_ids: str | None) -> List[int]:
    if raw_gpu_ids is None:
        return []
    gpu_ids = []
    for chunk in raw_gpu_ids.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        gpu_ids.append(int(chunk))
    return gpu_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PCA-codebook CC model with txt-defined train/val splits.")
    parser.add_argument("--rgb-dir", default=DEFAULT_RGB_DIR)
    parser.add_argument("--ms-dir", default=DEFAULT_MS_DIR)
    parser.add_argument("--wp-dir", default=DEFAULT_WP_DIR)
    parser.add_argument("--train-txt", default=DEFAULT_TRAIN_TXT)
    parser.add_argument("--val-txt", default=DEFAULT_VAL_TXT)
    parser.add_argument("--test-txt", default=DEFAULT_TEST_TXT)
    parser.add_argument("--experiment-root", default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--task-name", default="pcanetrgb16minmax")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-ids", default="0,1,2,3", help="Comma-separated CUDA device ids for DataParallel.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--codebook-size", type=int, default=16)
    parser.add_argument("--basis-rank", type=int, default=4)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--unet-base-channels", type=int, default=32)
    parser.add_argument("--lambda-ms-recon", type=float, default=1.0)
    parser.add_argument("--lambda-rgb-recon", type=float, default=0.2)
    parser.add_argument("--lambda-cross", type=float, default=0.5)
    parser.add_argument("--lambda-vq", type=float, default=0.1)
    parser.add_argument("--enable-train-augment", action="store_true")
    return parser


def config_from_namespace(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        rgb_dir=args.rgb_dir,
        ms_dir=args.ms_dir,
        wp_dir=args.wp_dir,
        train_txt=args.train_txt,
        val_txt=args.val_txt,
        test_txt=args.test_txt,
        experiment_root=args.experiment_root,
        task_name=args.task_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
        resume=args.resume,
        device=args.device,
        gpu_ids=tuple(parse_gpu_ids_arg(args.gpu_ids)),
        seed=args.seed,
        patch_size=args.patch_size,
        codebook_size=args.codebook_size,
        basis_rank=args.basis_rank,
        hidden_channels=args.hidden_channels,
        unet_base_channels=args.unet_base_channels,
        lambda_ms_recon=args.lambda_ms_recon,
        lambda_rgb_recon=args.lambda_rgb_recon,
        lambda_cross=args.lambda_cross,
        lambda_vq=args.lambda_vq,
        train_augment=args.enable_train_augment,
    )


def make_dataloaders(config: TrainingConfig) -> Dict[str, object]:
    train_ids = read_sample_ids_from_txt(config.train_txt)
    val_ids = read_sample_ids_from_txt(config.val_txt)
    overlap = sorted(set(train_ids) & set(val_ids))
    if overlap:
        preview = ", ".join(overlap[:10])
        raise RuntimeError(f"Train/val txt overlap on {len(overlap)} sample ids: {preview}")

    train_samples = collect_sample_paths_from_ids(train_ids, config.rgb_dir, config.ms_dir, config.wp_dir)
    val_samples = collect_sample_paths_from_ids(val_ids, config.rgb_dir, config.ms_dir, config.wp_dir)

    train_dataset = PureColorMSIColorConstancyDatasetRGB16MinMax(
        train_samples,
        patch_size=config.patch_size,
        augment=config.train_augment,
    )
    val_dataset = PureColorMSIColorConstancyDatasetRGB16MinMax(
        val_samples,
        patch_size=config.patch_size,
        augment=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return {"train": train_loader, "val": val_loader, "num_train": len(train_dataset), "num_val": len(val_dataset)}


def build_device(device_name: str) -> torch.device:
    if torch.cuda.is_available() and device_name.startswith("cuda"):
        return torch.device(device_name)
    return torch.device("cpu")


def build_scheduler(optimizer, config: TrainingConfig):
    warmup_epochs = max(0, min(config.warmup_epochs, config.epochs))
    schedulers = []
    milestones = []
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0 / 20.0,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        schedulers.append(warmup)
        milestones.append(warmup_epochs)
    cosine_epochs = max(1, config.epochs - warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=config.lr * config.min_lr_ratio,
    )
    schedulers.append(cosine)
    if len(schedulers) == 1:
        return schedulers[0]
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_val_angular: float,
    save_dir: Path,
    task_name: str,
    is_best: bool,
) -> None:
    checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_angular": best_val_angular,
    }
    torch.save(checkpoint, save_dir / f"{task_name}_full.pth")
    torch.save(model.state_dict(), save_dir / f"{task_name}_last.pth")
    if is_best:
        torch.save(model.state_dict(), save_dir / f"{task_name}_best.pth")


def run_epoch(
    model,
    loader: DataLoader,
    device: torch.device,
    optimizer,
    config: TrainingConfig,
    train: bool,
    epoch_index: int,
    total_epochs: int,
) -> Dict[str, float]:
    metric_sums = {"total": 0.0, "angular": 0.0, "ms_recon": 0.0, "rgb_recon": 0.0, "cross": 0.0, "vq": 0.0}
    num_batches = 0
    angular_errors = []

    model.train(mode=train)
    phase = "train" if train else "val"
    progress = tqdm(loader, desc=f"Epoch {epoch_index + 1}/{total_epochs} [{phase}]", leave=True)

    for batch in progress:
        rgb = batch["rgb"].to(device, non_blocking=True)
        ms = batch["ms"].to(device, non_blocking=True)
        white_point = batch["white_point"].to(device, non_blocking=True)
        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(rgb=rgb, ms=ms)
            losses = compute_total_loss(
                outputs=outputs,
                rgb=rgb,
                ms=ms,
                illuminant_gt=white_point,
                lambda_ms_recon=config.lambda_ms_recon,
                lambda_rgb_recon=config.lambda_rgb_recon,
                lambda_cross=config.lambda_cross,
                lambda_vq=config.lambda_vq,
            )
            if train:
                losses["total"].backward()
                optimizer.step()
            else:
                batch_errors = angular_errors_radians(outputs["white_point"], white_point)
                angular_errors.extend(batch_errors.detach().cpu().tolist())

        num_batches += 1
        for key in metric_sums:
            metric_sums[key] += losses[key].item()
        progress.set_postfix(total=f"{losses['total'].item():.4f}", angular_deg=f"{radians_to_degrees(losses['angular'].item()):.3f}")

    metrics = {key: value / max(1, num_batches) for key, value in metric_sums.items()}
    if not train:
        metrics["angular_stats_deg"] = summarize_angular_errors_deg(angular_errors)
    return metrics


def build_model(config: TrainingConfig, device: torch.device) -> torch.nn.Module:
    model = PCACodebookColorConstancy(
        patch_size=config.patch_size,
        codebook_size=config.codebook_size,
        basis_rank=config.basis_rank,
        hidden_channels=config.hidden_channels,
        unet_base_channels=config.unet_base_channels,
    )
    if device.type == "cuda":
        gpu_ids = list(config.gpu_ids)
        if gpu_ids:
            return torch.nn.DataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0]).to(device)
        return model.to(device)
    return model.to(device)


def train_model(config: TrainingConfig) -> Dict[str, object]:
    seed_everything(config.seed)
    device = build_device(config.device)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    experiment_root = Path(config.experiment_root)
    save_dir = experiment_root / "models" / config.task_name
    log_dir = experiment_root / "log_dir" / f"{config.task_name}_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    dataloaders = make_dataloaders(config)
    model = build_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = build_scheduler(optimizer, config)

    start_epoch = 0
    best_val_angular = float("inf")
    resume_path = save_dir / f"{config.task_name}_full.pth"
    if config.resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_val_angular = checkpoint.get("best_val_angular", float("inf"))

    writer = SummaryWriter(log_dir=str(log_dir))
    writer.add_text("config", str(asdict(config)))
    history = []

    for epoch in range(start_epoch, config.epochs):
        train_metrics = run_epoch(model, dataloaders["train"], device, optimizer, config, True, epoch, config.epochs)
        val_metrics = run_epoch(model, dataloaders["val"], device, optimizer, config, False, epoch, config.epochs)
        scheduler.step()

        for key, value in train_metrics.items():
            writer.add_scalar(f"train/{key}", value, epoch)
        for key, value in val_metrics.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    writer.add_scalar(f"val/{key}_{sub_key}", sub_value, epoch)
            else:
                writer.add_scalar(f"val/{key}", value, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        val_angular = val_metrics["angular"]
        is_best = val_angular < best_val_angular
        if is_best:
            best_val_angular = val_angular
        save_checkpoint(model, optimizer, scheduler, epoch, best_val_angular, save_dir, config.task_name, is_best)

        history.append(
            {
                "epoch": epoch + 1,
                "train": train_metrics,
                "val": val_metrics,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"train_total={train_metrics['total']:.4f} | "
            f"val_total={val_metrics['total']:.4f} | "
            f"val_ang_deg={radians_to_degrees(val_angular):.4f} | "
            f"best_val_ang_deg={radians_to_degrees(best_val_angular):.4f}"
        )

    writer.close()
    return {
        "task_name": config.task_name,
        "save_dir": str(save_dir),
        "log_dir": str(log_dir),
        "num_train": dataloaders["num_train"],
        "num_val": dataloaders["num_val"],
        "best_val_angular_rad": best_val_angular,
        "best_val_angular_deg": radians_to_degrees(best_val_angular),
        "history": history,
    }


def main() -> None:
    args = build_parser().parse_args()
    config = config_from_namespace(args)
    result = train_model(config)
    print(
        "Training complete | "
        f"task_name={result['task_name']} | "
        f"save_dir={result['save_dir']} | "
        f"best_val_angular_deg={result['best_val_angular_deg']:.4f}"
    )


if __name__ == "__main__":
    main()
