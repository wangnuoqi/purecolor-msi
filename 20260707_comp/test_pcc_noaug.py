from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
PCC_PROJECT_ROOT = Path("/mnt/d/nuoqi/Color-Constancy-PCC")
DEFAULT_DATA_PATH = Path("/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purecolor_20260624_rgbwp")
DEFAULT_SPLIT_TXT = PROJECT_ROOT / "Dataset" / "test.txt"
DEFAULT_CHECKPOINT = Path(
    "/mnt/d/nuoqi/Pure-Color/20260707_comp/models/pcc/purev3_listsplit_fold_0_20260707_192044/model_cc_b1.pth"
)

if str(PCC_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PCC_PROJECT_ROOT))

from config.settings import DEVICE, set_seed  # noqa: E402
from evaluation.Evaluator import Evaluator  # noqa: E402
from src.ModelOperator import ModelOperator  # noqa: E402
from src.list_split_dataset import CcListSplitData  # noqa: E402
from src.utils import print_single_metric  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PCC no-augmentation checkpoint on a txt-defined test split."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Path to model_cc_b1.pth")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="Dataset root")
    parser.add_argument("--split-txt", type=Path, default=DEFAULT_SPLIT_TXT, help="txt file listing test sample ids")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--single-gpu", action="store_true", help="Disable DataParallel when CUDA is available")
    parser.add_argument("--print-samples", type=int, default=5, help="How many best/worst samples to print")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=None,
        help="Optional directory to save per-sample predicted white points as <filename>.npy",
    )
    return parser.parse_args()


def build_dataloader(data_path: Path, split_txt: Path, batch_size: int, num_workers: int) -> tuple[DataLoader, List[str]]:
    stems = [line.strip() for line in split_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    dataset = CcListSplitData(str(data_path), str(split_txt))
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return dataloader, stems


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}


def load_checkpoint(model: ModelOperator, checkpoint_path: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    raw_state = torch.load(checkpoint_path, map_location=DEVICE)
    if not isinstance(raw_state, dict):
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")

    network = model._network
    try:
        network.load_state_dict(raw_state)
    except RuntimeError:
        try:
            network.load_state_dict(_strip_module_prefix(raw_state))
        except RuntimeError:
            module_network = network.module if hasattr(network, "module") else network
            module_network.load_state_dict(_strip_module_prefix(raw_state))


def angular_errors_deg(pred_rg: torch.Tensor, labels_rgb: torch.Tensor, safe_v: float = 0.999999) -> torch.Tensor:
    chrom_b = (1.0 - pred_rg.sum(dim=1, keepdim=True))
    pred_rgb = torch.cat((pred_rg, chrom_b), dim=1)
    dot = torch.clamp(
        torch.sum(normalize(pred_rgb, dim=1) * normalize(labels_rgb, dim=1), dim=1),
        -safe_v,
        safe_v,
    )
    return torch.rad2deg(torch.acos(dot))


def evaluate_checkpoint(
    checkpoint_path: Path,
    data_path: Path,
    split_txt: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    use_data_parallel: bool,
) -> Dict[str, object]:
    if not split_txt.is_file():
        raise FileNotFoundError(f"Split txt not found: {split_txt}")

    set_seed(seed)
    dataloader, sample_ids = build_dataloader(
        data_path=data_path,
        split_txt=split_txt,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    model = ModelOperator(use_data_parallel=use_data_parallel)
    load_checkpoint(model, checkpoint_path)
    model.evaluation_mode()

    evaluator = Evaluator()
    sample_results: List[Dict[str, float | str]] = []
    sample_offset = 0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(DEVICE, dtype=torch.float32)
            labels = labels.to(DEVICE, dtype=torch.float32)
            preds = model.predict(features)
            chrom_b = 1.0 - preds.sum(dim=1, keepdim=True)
            pred_rgb = torch.cat((preds, chrom_b), dim=1)
            batch_errors = angular_errors_deg(preds, labels).detach().cpu().tolist()
            pred_rgb_cpu = pred_rgb.detach().cpu().numpy()
            current_ids = sample_ids[sample_offset: sample_offset + len(batch_errors)]
            sample_offset += len(batch_errors)

            for sample_id, error, pred_white_point in zip(current_ids, batch_errors, pred_rgb_cpu):
                error_value = float(error)
                evaluator.add_error(error_value)
                sample_results.append(
                    {
                        "sample_id": sample_id,
                        "angular_error_deg": error_value,
                        "pred_white_point": [float(x) for x in pred_white_point.tolist()],
                    }
                )

    sample_results.sort(key=lambda item: float(item["angular_error_deg"]))
    metrics = evaluator.compute_metrics()
    return {
        "checkpoint": str(checkpoint_path),
        "data_path": str(data_path),
        "split_txt": str(split_txt),
        "device": str(DEVICE),
        "num_samples": len(sample_results),
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "samples": sample_results,
    }


def print_summary(result: Dict[str, object], print_samples: int) -> None:
    print(f"Checkpoint: {result['checkpoint']}")
    print(f"Data path: {result['data_path']}")
    print(f"Split txt: {result['split_txt']}")
    print(f"Device: {result['device']}")
    print(f"Test samples: {result['num_samples']}")
    print_single_metric(result["metrics"])

    samples = result["samples"]
    if print_samples > 0 and samples:
        print(f"Best {min(print_samples, len(samples))} samples:")
        for item in samples[:print_samples]:
            print(f"  {item['sample_id']}: {item['angular_error_deg']:.4f} deg")
        print(f"Worst {min(print_samples, len(samples))} samples:")
        for item in list(reversed(samples[-print_samples:])):
            print(f"  {item['sample_id']}: {item['angular_error_deg']:.4f} deg")


def maybe_write_json(result: Dict[str, object], output_json: Path | None) -> None:
    if output_json is None:
        return
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved JSON to: {output_json}")


def maybe_write_predictions(result: Dict[str, object], pred_dir: Path | None) -> None:
    if pred_dir is None:
        return
    pred_dir.mkdir(parents=True, exist_ok=True)
    for item in result["samples"]:
        output_path = pred_dir / f"{item['sample_id']}.npy"
        np.save(output_path, np.asarray(item["pred_white_point"], dtype=np.float32))
    print(f"Saved per-sample predictions to: {pred_dir}")


def main() -> None:
    args = parse_args()
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        split_txt=args.split_txt,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_data_parallel=not args.single_gpu,
    )
    print_summary(result, print_samples=args.print_samples)
    maybe_write_predictions(result, args.pred_dir)
    maybe_write_json(result, args.output_json)


if __name__ == "__main__":
    main()
