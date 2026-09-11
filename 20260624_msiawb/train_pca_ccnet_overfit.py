from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import train_intensity_guided_covariance_network_baseline as tigcn
import train_pca_ccnet as tpcc


DEFAULT_OVERFIT_MODEL_DIR = tpcc.DEFAULT_ROOT / "model_all" / "model-pca-ccnetof"
DEFAULT_OVERFIT_LOG_DIR = tpcc.DEFAULT_ROOT / "log_dir" / "pca-ccnetof"


def select_overfit_pairs(
    pairs: list[tigcn.SamplePair],
    fold: int,
    num_folds: int,
    seed: int,
    overfit_samples: int,
) -> list[tigcn.SamplePair]:
    if overfit_samples <= 0:
        raise ValueError(f"overfit_samples must be positive, got {overfit_samples}")

    train_idx, _ = tpcc.build_kfold_split(
        num_samples=len(pairs),
        n_splits=num_folds,
        fold=fold,
        seed=seed,
    )
    train_pairs = [pairs[i] for i in train_idx]
    selected = train_pairs[:overfit_samples]
    if not selected:
        raise RuntimeError("No training pairs selected for overfit run")
    return selected


def repeat_pairs(pairs: list[tigcn.SamplePair], repeat_factor: int) -> list[tigcn.SamplePair]:
    if repeat_factor <= 0:
        raise ValueError(f"repeat_factor must be positive, got {repeat_factor}")
    return pairs * repeat_factor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit a tiny subset with the PCA-CC Net.")
    parser.add_argument("--msi-dir", type=Path, default=tpcc.DEFAULT_MSI_DIR)
    parser.add_argument("--label-dir", type=Path, default=tpcc.DEFAULT_LABEL_DIR)
    parser.add_argument("--pure-source-dir", type=Path, default=tpcc.DEFAULT_PURE_SOURCE_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OVERFIT_MODEL_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_OVERFIT_LOG_DIR)
    parser.add_argument("--epochs", type=int, default=200)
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
    parser.add_argument("--overfit-samples", type=int, default=8)
    parser.add_argument("--repeat-factor", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tigcn.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() and args.device.startswith("cuda") else 0
    train_batch_size = args.train_batch_per_gpu * max(1, visible_gpus)

    pairs = tigcn.build_pure_pairs(args.pure_source_dir, args.msi_dir, args.label_dir)
    overfit_pairs = select_overfit_pairs(
        pairs=pairs,
        fold=args.fold,
        num_folds=args.num_folds,
        seed=args.seed,
        overfit_samples=args.overfit_samples,
    )
    repeated_train_pairs = repeat_pairs(overfit_pairs, args.repeat_factor)

    train_dataset = tigcn.MsiWhitePointDataset(
        repeated_train_pairs,
        sensor_max=args.sensor_max,
        min_norm=args.min_norm,
        max_norm=args.max_norm,
        is_train=False,
    )
    eval_dataset = tigcn.MsiWhitePointDataset(
        overfit_pairs,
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
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.test_batch,
        shuffle=False,
        num_workers=args.test_workers,
        collate_fn=tigcn.collate_batch,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = tpcc.PcaCcNet(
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
        f"pca_ccnet_overfit{len(overfit_pairs)}"
        f"_rep{args.repeat_factor}"
        f"_fold{args.fold}"
        f"_hid{args.hidden_channels}"
        f"_n{args.selection_ratio:.4f}"
        f"_seed{args.seed}"
    )
    writer = SummaryWriter(log_dir=str(args.log_dir / run_name))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.model_dir / f"{run_name}_best.pt"

    selected_stems = ", ".join(pair.stem for pair in overfit_pairs[: min(8, len(overfit_pairs))])
    print(
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')} "
        f"visible_gpu_count={visible_gpus} "
        f"train_batch_per_gpu={args.train_batch_per_gpu} "
        f"train_batch_total={train_batch_size} "
        f"test_batch={args.test_batch}"
    )
    print(
        f"overfit_samples={len(overfit_pairs)} "
        f"repeat_factor={args.repeat_factor} "
        f"train_instances={len(repeated_train_pairs)}"
    )
    print(f"selected_stems={selected_stems}")

    best_eval = float("inf")
    for epoch in range(args.epochs):
        train_loss, train_mean_ang = tpcc.train_one_epoch(model, train_loader, optimizer, device)
        eval_loss, eval_mean_ang, eval_median_ang = tpcc.evaluate(model, eval_loader, device)
        scheduler.step()

        writer.add_scalar("loss/train_cos", train_loss, epoch)
        writer.add_scalar("angular/train_mean_deg", train_mean_ang, epoch)
        writer.add_scalar("loss/overfit_eval_cos", eval_loss, epoch)
        writer.add_scalar("angular/overfit_eval_mean_deg", eval_mean_ang, epoch)
        writer.add_scalar("angular/overfit_eval_median_deg", eval_median_ang, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        if eval_mean_ang < best_eval:
            best_eval = eval_mean_ang
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_mean_ang": train_mean_ang,
                    "overfit_eval_loss": eval_loss,
                    "overfit_eval_mean_ang": eval_mean_ang,
                    "overfit_eval_median_ang": eval_median_ang,
                    "selected_stems": [pair.stem for pair in overfit_pairs],
                },
                best_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_ang={train_mean_ang:.4f} "
            f"overfit_ang={eval_mean_ang:.4f} "
            f"overfit_median_ang={eval_median_ang:.4f} "
            f"train_loss={train_loss:.6f} "
            f"overfit_loss={eval_loss:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.8f}"
        )

    writer.close()
    print(f"best_model={best_path}")
    print(f"tensorboard_logdir={args.log_dir / run_name}")


if __name__ == "__main__":
    main()
