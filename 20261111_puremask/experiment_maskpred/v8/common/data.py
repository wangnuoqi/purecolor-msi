"""Manifest-backed raw/bilateral training views for V8 Exp-A."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


FILTER = {"d": 7, "sigma_color": 40, "sigma_space": 5}


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def read_ids(path):
    with Image.open(path) as image:
        ids = np.asarray(image)
    if ids.ndim != 2 or ids.dtype.kind not in "ui":
        raise ValueError(f"Expected a single-channel integer instance ID image: {path}")
    return ids.astype(np.int64, copy=False)


def bilateral_filter_rgb(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HxWx3 uint8 RGB image")
    return cv2.bilateralFilter(rgb, FILTER["d"], FILTER["sigma_color"],
                              FILTER["sigma_space"])


def split_rows(rows, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("relation validation fraction must be between zero and one")
    training, heldout = [], []
    for row in rows:
        group = row.get("source_sample") or row["sample"]
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64
        (heldout if value < fraction else training).append(row)
    if not training or not heldout:
        raise ValueError("sample hash split produced an empty partition")
    return training, heldout


class DualViewDataset(Dataset):
    def __init__(self, manifest, *, augment, seed, rows=None, validate_files=True,
                 image_column="image_norm_srgb", image_dir=None, filtered_dir=None):
        self.manifest = Path(manifest).resolve()
        self.image_column = image_column
        self.filtered_dir = filtered_dir
        self.image_dir = image_dir
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        if rows is None:
            with self.manifest.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
        self.rows = [row for row in rows if row.get("split", "train") == "train"]
        if not self.rows:
            raise ValueError(f"No training rows in {self.manifest}")
        for row in self.rows:
            for key in ("sample", image_column, "instance_ids"):
                if not row.get(key):
                    raise ValueError(f"Missing {key} in {self.manifest}")
            if validate_files:
                paths = [self.image_path(row), self.manifest.parent / row["instance_ids"]]
                if self.filtered_dir is not None:
                    paths.append(self.filtered_dir / self.image_path(row).name)
                for path in paths:
                    if not path.is_file():
                        raise FileNotFoundError(path)

    def image_path(self, row):
        path = Path(row[self.image_column])
        return self.image_dir / path.name if self.image_dir is not None else self.manifest.parent / path

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.image_path(row)
        ids_path = self.manifest.parent / row["instance_ids"]
        raw = read_rgb(image_path)
        ids = read_ids(ids_path)
        if ids.shape != raw.shape[:2]:
            raise ValueError(f"Input/instance-ID size mismatch: {row['sample']}")
        if self.filtered_dir is not None:
            bilateral = read_rgb(self.filtered_dir / image_path.name)
            if bilateral.shape != raw.shape:
                raise ValueError(f"Paired input size mismatch: {row['sample']}")
        else:
            bilateral = bilateral_filter_rgb(raw) if self.image_dir is None else None
        if self.augment:
            digest = hashlib.sha256(
                f"{self.seed}:{self.epoch}:{row['sample']}".encode()).digest()
            if digest[0] & 1:
                raw, ids = raw[:, ::-1], ids[:, ::-1]
                if bilateral is not None:
                    bilateral = bilateral[:, ::-1]
            if digest[1] & 1:
                raw, ids = raw[::-1], ids[::-1]
                if bilateral is not None:
                    bilateral = bilateral[::-1]
        item = {
            "rgb": torch.from_numpy(raw.copy()).permute(2, 0, 1).float() / 255,
            "instance_ids": torch.from_numpy(ids.copy()).long(),
            "sample": row["sample"],
        }
        if bilateral is not None:
            item["rgb_bilateral"] = torch.from_numpy(bilateral.copy()).permute(2, 0, 1).float() / 255
        return item
