from __future__ import annotations

import json
import shutil
from pathlib import Path


JSON_PATH = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/classification_state_gui_new.json")
RAW_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/RAW")
DATA_DIR = Path("/mnt/d/nuoqi/Pure-Color/MSI-pipeline/Data")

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


def collect_supported_records(records: list[dict]) -> tuple[list[dict], int]:
    supported_records: list[dict] = []
    skipped = 0

    for record in records:
        source_name = str(record.get("SourceName", "")).strip()
        category = str(record.get("Category", "")).strip().lower()
        if not source_name or category not in CATEGORY_TO_FOLDER:
            skipped += 1
            continue
        supported_records.append(record)

    return supported_records, skipped


def pair_records_with_raw_files(records: list[dict], raw_dir: Path) -> list[tuple[dict, Path]]:
    raw_files = sorted(raw_dir.glob("*.raw"))

    if len(records) != len(raw_files):
        raise ValueError(
            "Record count does not match RAW file count: "
            f"{len(records)} vs {len(raw_files)}"
        )

    return list(zip(records, raw_files))


def classify_raw_files(
    record_raw_pairs: list[tuple[dict, Path]],
    data_dir: Path,
) -> tuple[int, int, int]:
    copied = 0
    skipped = 0
    missing = 0

    for record, raw_file in record_raw_pairs:
        category = str(record.get("Category", "")).strip().lower()
        target_folder_name = CATEGORY_TO_FOLDER.get(category)
        if target_folder_name is None:
            skipped += 1
            continue
        if not raw_file.exists():
            missing += 1
            print(f"[missing] {raw_file}")
            continue

        target_dir = data_dir / target_folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / raw_file.name
        shutil.copy2(raw_file, target_path)
        copied += 1
        print(f"[copied] {raw_file.name} -> {target_folder_name}")

    return copied, skipped, missing


def summarize_time_offsets(record_raw_pairs: list[tuple[dict, Path]]) -> tuple[int, int, int]:
    offsets: list[int] = []
    for record, raw_file in record_raw_pairs:
        source_prefix = Path(str(record["SourceName"])).stem
        raw_prefix = raw_file.stem.split("_", 1)[0]
        offsets.append(int(raw_prefix.removeprefix("IMG")) - int(source_prefix.removeprefix("IMG")))

    if not offsets:
        return 0, 0, 0
    return min(offsets), max(offsets), round(sum(offsets) / len(offsets))


def clear_output_dirs(data_dir: Path) -> None:
    for folder_name in CATEGORY_TO_FOLDER.values():
        target_dir = data_dir / folder_name
        if target_dir.exists():
            shutil.rmtree(target_dir)


def main() -> None:
    records = load_records(JSON_PATH)
    supported_records, skipped = collect_supported_records(records)
    record_raw_pairs = pair_records_with_raw_files(records, RAW_DIR)
    clear_output_dirs(DATA_DIR)
    copied, skipped, missing = classify_raw_files(record_raw_pairs, DATA_DIR)
    min_offset, max_offset, avg_offset = summarize_time_offsets(record_raw_pairs)

    print()
    print(f"records total: {len(records)}")
    print(f"supported records: {len(supported_records)}")
    print(f"raw files: {len(record_raw_pairs)}")
    print(f"copied: {copied}")
    print(f"skipped: {skipped}")
    print(f"missing: {missing}")
    print(f"time offset range: {min_offset} to {max_offset}")
    print(f"time offset avg: {avg_offset}")
    print(f"output_dir: {DATA_DIR}")


if __name__ == "__main__":
    main()
