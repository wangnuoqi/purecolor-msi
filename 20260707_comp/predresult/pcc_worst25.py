from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_pcc_noaug import DEFAULT_CHECKPOINT, DEFAULT_DATA_PATH, DEFAULT_SPLIT_TXT, evaluate_checkpoint  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find PCC worst-25%% test samples and attach matching PCNet predictions."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="PCC checkpoint path")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="PCC dataset root")
    parser.add_argument("--split-txt", type=Path, default=DEFAULT_SPLIT_TXT, help="Test split txt")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size for PCC reevaluation")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--single-gpu", action="store_true", help="Disable DataParallel when CUDA is available")
    parser.add_argument(
        "--pcnet-dir",
        type=Path,
        default=PROJECT_ROOT / "predresult" / "pcanet",
        help="Directory containing PCNet per-sample prediction npy files",
    )
    parser.add_argument(
        "--output-txt",
        type=Path,
        default=PROJECT_ROOT / "predresult" / "pcc_worst25.txt",
        help="Output txt path",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        split_txt=args.split_txt,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_data_parallel=not args.single_gpu,
    )

    samples = list(result["samples"])
    if not samples:
        raise RuntimeError("No PCC samples were evaluated.")

    worst_count = max(1, math.ceil(len(samples) * 0.25))
    worst_samples = list(reversed(samples[-worst_count:]))

    args.output_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = ["sample_name\tpcc_angular_error_deg\tpcnet_pred_white_point"]
    for item in worst_samples:
        sample_name = str(item["sample_id"])
        pcnet_path = args.pcnet_dir / f"{sample_name}.npy"
        if not pcnet_path.is_file():
            raise FileNotFoundError(f"Missing PCNet prediction file: {pcnet_path}")
        pcnet_pred = np.load(pcnet_path).astype(np.float32).tolist()
        pred_text = ",".join(f"{value:.8f}" for value in pcnet_pred)
        lines.append(f"{sample_name}\t{float(item['angular_error_deg']):.8f}\t{pred_text}")

    args.output_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {worst_count} PCC worst-25% samples to: {args.output_txt}")


if __name__ == "__main__":
    main()
