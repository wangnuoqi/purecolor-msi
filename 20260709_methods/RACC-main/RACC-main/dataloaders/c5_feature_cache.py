import hashlib
import json
import os
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
C5_FEATURE_CACHE_DIRNAME = "c5_feature_cache"
CACHE_VERSION = 1


class C5FeatureCacheDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.file_names = manifest["files"]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):
        cache_path = self.cache_dir / self.file_names[index]
        item = torch.load(cache_path, map_location="cpu")
        if "target" not in item:
            item["target"] = item["illum"]
        return item


def should_use_c5_feature_cache(args):
    model_name = getattr(args, "model_basename", getattr(args, "model_name", ""))
    model_name = str(model_name).split("#")[0]
    return model_name in {"c5", "c5_native"} and int(
        getattr(args, "use_augmentation", 0)
    ) == 0


def maybe_wrap_c5_cached_datasets(args, train_dataset, val_dataset, project_root=None):
    if not should_use_c5_feature_cache(args):
        return train_dataset, val_dataset

    cache_root = Path(project_root or PROJECT_ROOT) / C5_FEATURE_CACHE_DIRNAME
    train_metadata = build_c5_cache_metadata(args, "train")
    val_metadata = build_c5_cache_metadata(args, "val")
    train_cache_key = build_c5_cache_key(train_metadata)
    val_cache_key = build_c5_cache_key(val_metadata)

    return (
        ensure_c5_feature_cache_dataset(
            dataset=train_dataset,
            cache_root=cache_root,
            cache_key=train_cache_key,
            split_name="train",
            cache_metadata=train_metadata,
        ),
        ensure_c5_feature_cache_dataset(
            dataset=val_dataset,
            cache_root=cache_root,
            cache_key=val_cache_key,
            split_name="val",
            cache_metadata=val_metadata,
        ),
    )


def ensure_c5_feature_cache_dataset(
    dataset, cache_root, cache_key, split_name, cache_metadata
):
    cache_dir = Path(cache_root) / cache_key
    manifest_path = cache_dir / "manifest.json"
    expected_count = len(dataset)

    if is_c5_feature_cache_valid(
        manifest_path=manifest_path,
        split_name=split_name,
        cache_metadata=cache_metadata,
        expected_count=expected_count,
    ):
        return C5FeatureCacheDataset(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    file_names = []
    for index in range(expected_count):
        item = dataset[index]
        cache_item = {
            "input": _to_float_tensor(item["input"]),
            "illum": _to_float_tensor(item["illum"]),
            "target": _to_float_tensor(item.get("target", item["illum"])),
            "scene_name": str(item.get("scene_name", index)),
        }
        file_name = f"{index:06d}.pt"
        torch.save(cache_item, cache_dir / file_name)
        file_names.append(file_name)

    manifest = {
        "cache_version": CACHE_VERSION,
        "split_name": split_name,
        "sample_count": expected_count,
        "metadata": cache_metadata,
        "files": file_names,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return C5FeatureCacheDataset(cache_dir)


def is_c5_feature_cache_valid(
    manifest_path, split_name, cache_metadata, expected_count
):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return False

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    if manifest.get("cache_version") != CACHE_VERSION:
        return False
    if manifest.get("split_name") != split_name:
        return False
    if manifest.get("sample_count") != expected_count:
        return False
    if manifest.get("metadata") != cache_metadata:
        return False

    file_names = manifest.get("files", [])
    if len(file_names) != expected_count:
        return False

    cache_dir = manifest_path.parent
    for file_name in file_names:
        if not (cache_dir / file_name).exists():
            return False

    return True


def build_c5_cache_metadata(args, split_name):
    metadata = {
        "dataset_format": getattr(args, "dataset_format", "legacy"),
        "input_size": int(getattr(args, "input_size", 0)),
        "model_basename": str(
            getattr(args, "model_basename", getattr(args, "model_name", "c5"))
        ).split("#")[0],
        "split_name": split_name,
    }

    if metadata["dataset_format"] == "txt_split":
        metadata.update(
            {
                "split_txt": os.path.abspath(
                    str(getattr(args, "train_txt" if split_name == "train" else "val_txt"))
                ),
                "rgb_dir": os.path.abspath(str(getattr(args, "rgb_dir"))),
                "wp_dir": os.path.abspath(str(getattr(args, "wp_dir"))),
            }
        )
        return metadata

    source_dirs = getattr(args, "data_dir" if split_name == "train" else "val_dir", [])
    metadata["source_dirs"] = [os.path.abspath(str(item)) for item in source_dirs]
    return metadata


def build_c5_cache_key(cache_metadata):
    payload = json.dumps(cache_metadata, sort_keys=True)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    dataset_format = cache_metadata["dataset_format"]
    input_size = cache_metadata["input_size"]
    split_name = cache_metadata["split_name"]
    return f"c5_{dataset_format}_resize{input_size}_{split_name}_{digest}"


def _to_float_tensor(value):
    if torch.is_tensor(value):
        return value.detach().cpu().to(dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32)
