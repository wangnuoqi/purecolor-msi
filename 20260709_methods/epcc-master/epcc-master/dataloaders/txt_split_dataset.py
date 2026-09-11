from pathlib import Path

import numpy as np
import png
import torch

from params import *
from utils import *

from .txt_split_index import collect_txt_split_records

try:
    import kornia
except ImportError:
    kornia = None


def _require_kornia():
    if kornia is None:
        raise ImportError("kornia is required for EPCC txt_split dataset features")


def read_png_img(path: Path) -> np.ndarray:
    reader = png.Reader(filename=str(path))
    width, height, rows, info = reader.asDirect()
    bit_depth = info["bitdepth"]
    planes = info["planes"]

    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit depth {bit_depth} for {path}")

    dtype = np.uint8 if bit_depth == 8 else np.uint16
    np_img = np.asarray(list(rows), dtype=dtype).reshape(height, width, planes)
    if info["greyscale"]:
        np_img = np.repeat(np_img[..., :1], 3, axis=2)
    elif planes in (3, 4):
        np_img = np_img[..., :3]
    else:
        raise ValueError(f"Unsupported PNG channel layout with {planes} planes for {path}")

    max_value = float((1 << bit_depth) - 1)
    return np.clip(np_img.astype(np.float32) / max_value, 0, 1).astype(np.float32)


class TxtSplitGeneralDataset:
    def __init__(self, split_txt, rgb_dir, wp_dir, transform=None, **kwargs):
        self.records = collect_txt_split_records(split_txt, rgb_dir, wp_dir)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        img = read_png_img(record.rgb_path)
        illum = np.load(record.wp_path).astype(np.float32)
        ret = {
            "scene_name": record.sample_id,
            "img": img,
            "input": img,
            "illum": illum,
            "cm_65": None,
            "cm_28": None,
        }
        return ret if self.transform is None else self.transform(ret)


class TxtSplitTorchDataset(torch.utils.data.Dataset):
    def __init__(self, split_txt, rgb_dir, wp_dir, transform=None, **kwargs):
        self.records = collect_txt_split_records(split_txt, rgb_dir, wp_dir)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def extract_features(self, ret):
        ret["target"] = ret["illum"]
        return ret

    def __getitem__(self, index):
        record = self.records[index]
        img = read_png_img(record.rgb_path)
        illum = np.load(record.wp_path).astype(np.float32)
        ret = {
            "scene_name": record.sample_id,
            "img": img,
            "input": torch.from_numpy(img).permute(2, 0, 1).float(),
            "illum": torch.from_numpy(illum).float(),
        }
        if self.transform is not None:
            ret = self.transform(ret)
        return self.extract_features(ret)


class TxtSplitPCCDataset(TxtSplitTorchDataset):
    def extract_features(self, ret):
        img = ret["input"]
        feature_data = extract_statistical_features(
            img,
            channel_first=True,
            thresh_dark=PCCParams.thresh_dark,
            thresh_saturation=PCCParams.thresh_saturation,
        )
        ret["input"] = feature_data
        ret["target"] = ret["illum"]
        return ret


class TxtSplitEdgePCCDataset(TxtSplitTorchDataset):
    def extract_features(self, ret):
        _require_kornia()
        img = ret["input"]
        feature_data = extract_statistical_features(
            img,
            channel_first=True,
            thresh_dark=PCCParams.thresh_dark,
            thresh_saturation=PCCParams.thresh_saturation,
        )

        edge_img = kornia.filters.sobel(img.unsqueeze(0)).squeeze()
        edge_feature_data = extract_statistical_features(
            edge_img,
            channel_first=True,
            thresh_dark=PCCParams.thresh_dark,
            thresh_saturation=float("inf"),
        )
        ret["input"] = torch.cat([feature_data, edge_feature_data], dim=0)
        ret["target"] = ret["illum"]
        return ret
