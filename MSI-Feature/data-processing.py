from __future__ import annotations

import json
import shutil
from pathlib import Path
# 根据文件名提取 raw，跳过带灰卡的图。
# 目标文件来自于 json 中的记录。
# 

JSON_PATH = Path(
    "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/classification_state_gui_new.json"
)
RAW_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/RAW")
DATA_DIR = Path("/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/MSI-raw/Data")

CATEGORY_TO_FOLDER = {
    "mixcolor": "mix color",
    "purecolor": "pure color",
}


def load_records(json_path: Path) -> list[dict]:
    with json_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    records = data.get("Records", [])
    if not isinstance(records, list):
        raise ValueError("JSON field 'Records' is not a list.")
    return records


def build_raw_index(raw_dir: Path) -> dict[str, Path]:
    raw_index: dict[str, Path] = {}
    for raw_file in raw_dir.glob("*.raw"):
        prefix = raw_file.stem.split("_", 1)[0]
        raw_index.setdefault(prefix, raw_file)
    return raw_index


def classify_raw_files(
    records: list[dict],
    raw_index: dict[str, Path],
    data_dir: Path,
) -> tuple[int, int, int]:
    copied = 0
    skipped = 0
    missing = 0

    for record in records[::2]:
        source_name = str(record.get("SourceName", "")).strip()
        category = str(record.get("Category", "")).strip().lower()

        if not source_name:
            skipped += 1
            continue

        target_folder_name = CATEGORY_TO_FOLDER.get(category)
        if target_folder_name is None:
            skipped += 1
            continue

        source_prefix = Path(source_name).stem
        raw_file = raw_index.get(source_prefix)
        if raw_file is None:
            missing += 1
            print(f"[missing] {source_name}")
            continue

        target_dir = data_dir / target_folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / raw_file.name
        shutil.copy2(raw_file, target_path)
        copied += 1
        print(f"[copied] {raw_file.name} -> {target_folder_name}")

    return copied, skipped, missing


def main() -> None:
    records = load_records(JSON_PATH)
    raw_index = build_raw_index(RAW_DIR)
    copied, skipped, missing = classify_raw_files(records, raw_index, DATA_DIR)

    print()
    print(f"records selected: {len(records[::2])}")
    print(f"copied: {copied}")
    print(f"skipped: {skipped}")
    print(f"missing: {missing}")


if __name__ == "__main__":
    main()
