from dataclasses import dataclass
from pathlib import Path
from typing import List, Union


@dataclass(frozen=True)
class TxtSplitRecord:
    sample_id: str
    rgb_path: Path
    wp_path: Path


def read_sample_ids_from_txt(txt_path: Union[str, Path]) -> List[str]:
    txt_path = Path(txt_path)
    if not txt_path.is_file():
        raise FileNotFoundError(f"Split txt not found: {txt_path}")
    sample_ids = [
        line.strip()
        for line in txt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not sample_ids:
        raise RuntimeError(f"No sample ids found in split txt: {txt_path}")
    return sample_ids


def collect_txt_split_records(
    txt_path: Union[str, Path], rgb_dir: Union[str, Path], wp_dir: Union[str, Path]
) -> List[TxtSplitRecord]:
    sample_ids = read_sample_ids_from_txt(txt_path)
    rgb_dir = Path(rgb_dir)
    wp_dir = Path(wp_dir)
    records: list[TxtSplitRecord] = []
    missing: list[str] = []

    for sample_id in sample_ids:
        rgb_path = rgb_dir / f"{sample_id}.png"
        wp_path = wp_dir / f"{sample_id}.npy"
        if not rgb_path.is_file():
            missing.append(str(rgb_path))
        if not wp_path.is_file():
            missing.append(str(wp_path))
        records.append(
            TxtSplitRecord(sample_id=sample_id, rgb_path=rgb_path, wp_path=wp_path)
        )

    if missing:
        preview = "\n".join(missing[:10])
        raise RuntimeError(f"Split references missing files ({len(missing)} total):\n{preview}")
    return records
