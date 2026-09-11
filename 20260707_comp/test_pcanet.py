from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
REFERENCE_PROJECT_ROOT_CANDIDATES = (
    Path(r"D:\nuoqi\PGSAC\20260706_pcabasednet"),
    Path("/mnt/d/nuoqi/PGSAC/20260706_pcabasednet"),
)


def resolve_reference_project_root() -> Path:
    for candidate in REFERENCE_PROJECT_ROOT_CANDIDATES:
        if candidate.exists():
            return candidate
    return REFERENCE_PROJECT_ROOT_CANDIDATES[-1]


REFERENCE_PROJECT_ROOT = resolve_reference_project_root()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(REFERENCE_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(REFERENCE_PROJECT_ROOT))

from split_data import collect_sample_paths_from_ids, read_sample_ids_from_txt  # noqa: E402
from train_pcanet import (  # noqa: E402
    DEFAULT_EXPERIMENT_ROOT,
    DEFAULT_TEST_TXT,
    DEFAULT_MS_DIR,
    DEFAULT_RGB_DIR,
    DEFAULT_WP_DIR,
    TrainingConfig,
    angular_errors_radians,
    build_device,
    compute_total_loss,
    seed_everything,
    summarize_angular_errors_deg,
)
from twobranch_cc.dataset import PureColorMSIColorConstancyDataset  # noqa: E402
from twobranch_cc.models.pca_codebook_cc import PCACodebookColorConstancy  # noqa: E402


def resolve_existing_path(*candidates: str | Path) -> str:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return str(path)
    return str(Path(candidates[-1]))


def build_parser() -> argparse.ArgumentParser:
    default_experiment_root = resolve_existing_path(PROJECT_ROOT, DEFAULT_EXPERIMENT_ROOT)
    default_split_txt = resolve_existing_path(PROJECT_ROOT / "Dataset" / "test.txt", PROJECT_ROOT / "test.txt", DEFAULT_TEST_TXT)
    default_rgb_dir = resolve_existing_path(
        "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize",
        DEFAULT_RGB_DIR,
    )
    default_ms_dir = resolve_existing_path(
        "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/msi_input",
        DEFAULT_MS_DIR,
    )
    default_wp_dir = resolve_existing_path(
        "/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_wp",
        DEFAULT_WP_DIR,
    )

    parser = argparse.ArgumentParser(description="Test a PCA-codebook CC checkpoint on a txt-defined split.")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint path. Overrides experiment-root/task-name.")
    parser.add_argument("--experiment-root", default=default_experiment_root)
    parser.add_argument("--task-name", default="txt_split_v1_4gpu")
    parser.add_argument("--split-txt", default=default_split_txt)
    parser.add_argument("--rgb-dir", default=default_rgb_dir)
    parser.add_argument("--ms-dir", default=default_ms_dir)
    parser.add_argument("--wp-dir", default=default_wp_dir)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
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
    parser.add_argument("--output-json", default=None)
    parser.add_argument(
        "--pred-dir",
        default=None,
        help="Optional directory to save per-sample predicted white points as <filename>.npy",
    )
    parser.add_argument("--print-samples", type=int, default=5)
    return parser


def build_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        rgb_dir=args.rgb_dir,
        ms_dir=args.ms_dir,
        wp_dir=args.wp_dir,
        test_txt=args.split_txt,
        experiment_root=args.experiment_root,
        task_name=args.task_name,
        val_batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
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
        train_augment=False,
    )


def resolve_checkpoint_path(config: TrainingConfig, checkpoint_override: Optional[str]) -> Path:
    if checkpoint_override:
        return Path(checkpoint_override)
    candidates = (
        Path(config.experiment_root) / "models" / config.task_name / f"{config.task_name}_best.pth",
        Path(config.experiment_root) / "models" / "pcanet" / f"{config.task_name}_best.pth",
        PROJECT_ROOT / "models" / "pcanet" / f"{config.task_name}_best.pth",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_dataloader(config: TrainingConfig) -> Dict[str, object]:
    sample_ids = read_sample_ids_from_txt(config.test_txt)
    samples = collect_sample_paths_from_ids(sample_ids, config.rgb_dir, config.ms_dir, config.wp_dir)
    dataset = PureColorMSIColorConstancyDataset(samples, patch_size=config.patch_size, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return {"loader": loader, "num_samples": len(dataset)}


def build_model(config: TrainingConfig, device: torch.device) -> torch.nn.Module:
    model = PCACodebookColorConstancy(
        patch_size=config.patch_size,
        codebook_size=config.codebook_size,
        basis_rank=config.basis_rank,
        hidden_channels=config.hidden_channels,
        unet_base_channels=config.unet_base_channels,
    )
    return model.to(device)


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}


def load_model_weights(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        model.load_state_dict(_strip_module_prefix(state_dict))


def evaluate(config: TrainingConfig, checkpoint_path: Path) -> Dict[str, Any]:
    seed_everything(config.seed)
    device = build_device(config.device)
    dataloader_info = build_dataloader(config)
    model = build_model(config, device)
    load_model_weights(model, checkpoint_path, device)
    model.eval()

    metric_sums = {"total": 0.0, "angular": 0.0, "ms_recon": 0.0, "rgb_recon": 0.0, "cross": 0.0, "vq": 0.0}
    num_batches = 0
    angular_errors_all: List[float] = []
    sample_results: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in dataloader_info["loader"]:
            rgb = batch["rgb"].to(device, non_blocking=True)
            ms = batch["ms"].to(device, non_blocking=True)
            white_point = batch["white_point"].to(device, non_blocking=True)
            sample_ids = list(batch["sample_id"])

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
            for key in metric_sums:
                metric_sums[key] += losses[key].item()
            num_batches += 1

            batch_errors = angular_errors_radians(outputs["white_point"], white_point)
            angular_errors_all.extend(batch_errors.detach().cpu().tolist())
            pred_cpu = outputs["white_point"].detach().cpu()
            gt_cpu = white_point.detach().cpu()
            err_deg_cpu = torch.rad2deg(batch_errors.detach().cpu())

            for sample_id, pred, gt, err_deg in zip(sample_ids, pred_cpu, gt_cpu, err_deg_cpu):
                sample_results.append(
                    {
                        "sample_id": sample_id,
                        "angular_error_deg": float(err_deg.item()),
                        "pred_white_point": [float(x) for x in pred.tolist()],
                        "gt_white_point": [float(x) for x in gt.tolist()],
                    }
                )

    losses_avg = {key: value / max(1, num_batches) for key, value in metric_sums.items()}
    sample_results.sort(key=lambda item: item["angular_error_deg"])
    return {
        "checkpoint_path": str(checkpoint_path),
        "task_name": config.task_name,
        "split_txt": config.test_txt,
        "num_samples": dataloader_info["num_samples"],
        "device": str(device),
        "losses": losses_avg,
        "angular_stats_deg": summarize_angular_errors_deg(angular_errors_all),
        "samples": sample_results,
    }


def print_summary(result: Dict[str, Any], print_samples: int) -> None:
    stats = result["angular_stats_deg"]
    losses = result["losses"]
    print(f"Checkpoint: {result['checkpoint_path']}")
    print(f"Task: {result['task_name']}")
    print(f"Split txt: {result['split_txt']}")
    print(f"Device: {result['device']}")
    print(f"Samples: {result['num_samples']}")
    print(
        "Losses | "
        f"total={losses['total']:.6f} | angular(rad)={losses['angular']:.6f} | "
        f"ms_recon={losses['ms_recon']:.6f} | rgb_recon={losses['rgb_recon']:.6f} | "
        f"cross={losses['cross']:.6f} | vq={losses['vq']:.6f}"
    )
    print(
        "Angular Error (deg) | "
        f"mean={stats['mean']:.4f} | median={stats['median']:.4f} | "
        f"trimean={stats['trimean']:.4f} | best25={stats['best25']:.4f} | "
        f"worst25={stats['worst25']:.4f}"
    )
    if print_samples > 0:
        print(f"Best {min(print_samples, len(result['samples']))} samples:")
        for item in result["samples"][:print_samples]:
            print(f"  {item['sample_id']}: {item['angular_error_deg']:.4f} deg")
        print(f"Worst {min(print_samples, len(result['samples']))} samples:")
        for item in list(reversed(result["samples"][-print_samples:])):
            print(f"  {item['sample_id']}: {item['angular_error_deg']:.4f} deg")


def maybe_write_predictions(result: Dict[str, Any], pred_dir: Optional[str]) -> None:
    if not pred_dir:
        return
    output_dir = Path(pred_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in result["samples"]:
        output_path = output_dir / f"{item['sample_id']}.npy"
        np.save(output_path, np.asarray(item["pred_white_point"], dtype=np.float32))
    print(f"Saved per-sample predictions to: {output_dir}")


def maybe_write_json(result: Dict[str, Any], output_json: Optional[str]) -> None:
    if not output_json:
        return
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved JSON to: {output_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)
    checkpoint_path = resolve_checkpoint_path(config, args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    result = evaluate(config, checkpoint_path)
    print_summary(result, args.print_samples)
    maybe_write_predictions(result, args.pred_dir)
    maybe_write_json(result, args.output_json)


if __name__ == "__main__":
    main()
