from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class SamplePaths:
    sample_id: str
    rgb_path: Path
    ms_path: Path
    wp_path: Path


def read_sample_ids_from_txt(txt_path: str | Path) -> List[str]:
    txt_path = Path(txt_path)
    if not txt_path.is_file():
        raise FileNotFoundError(f"Split txt not found: {txt_path}")
    sample_ids = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not sample_ids:
        raise RuntimeError(f"No sample ids found in split txt: {txt_path}")
    return sample_ids


def collect_sample_paths_from_ids(
    sample_ids: Sequence[str],
    rgb_dir: str | Path,
    ms_dir: str | Path,
    wp_dir: str | Path,
) -> List[SamplePaths]:
    rgb_dir = Path(rgb_dir)
    ms_dir = Path(ms_dir)
    wp_dir = Path(wp_dir)
    samples: List[SamplePaths] = []
    missing: List[str] = []

    for sample_id in sample_ids:
        rgb_path = rgb_dir / f"{sample_id}.png"
        ms_path = ms_dir / f"{sample_id}.npy"
        wp_path = wp_dir / f"{sample_id}.npy"
        if not rgb_path.is_file():
            missing.append(str(rgb_path))
        if not ms_path.is_file():
            missing.append(str(ms_path))
        if not wp_path.is_file():
            missing.append(str(wp_path))
        samples.append(SamplePaths(sample_id=sample_id, rgb_path=rgb_path, ms_path=ms_path, wp_path=wp_path))

    if missing:
        preview = "\n".join(missing[:10])
        raise RuntimeError(f"Split references missing files ({len(missing)} total):\n{preview}")
    return samples


def split_dataset_from_txts(
    training_txt: str | Path,
    val_txt: str | Path,
    rgb_dir: str | Path,
    ms_dir: str | Path,
    wp_dir: str | Path,
) -> Dict[str, List[SamplePaths]]:
    train_ids = read_sample_ids_from_txt(training_txt)
    val_ids = read_sample_ids_from_txt(val_txt)
    overlap = sorted(set(train_ids) & set(val_ids))
    if overlap:
        preview = ", ".join(overlap[:10])
        raise RuntimeError(f"Training/validation splits overlap on {len(overlap)} ids: {preview}")
    return {
        "train": collect_sample_paths_from_ids(train_ids, rgb_dir=rgb_dir, ms_dir=ms_dir, wp_dir=wp_dir),
        "val": collect_sample_paths_from_ids(val_ids, rgb_dir=rgb_dir, ms_dir=ms_dir, wp_dir=wp_dir),
    }
