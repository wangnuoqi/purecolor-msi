import numpy as np
import png
import torch

from params import *
from utils import *

from .txt_split_index import collect_txt_split_records

EPS = 1e-9

try:
    import kornia
except ImportError:
    kornia = None


def _require_kornia():
    if kornia is None:
        raise ImportError("kornia is required for C5 txt_split dataset features")


def read_png_img(path) -> np.ndarray:
    reader = png.Reader(filename=str(path))
    width, height, rows, info = reader.asDirect()
    bit_depth = info["bitdepth"]
    planes = info["planes"]

    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit depth {bit_depth} for {path}")

    dtype = np.uint8 if bit_depth == 8 else np.uint16
    img = np.asarray(list(rows), dtype=dtype).reshape(height, width, planes)
    if info["greyscale"]:
        img = np.repeat(img[..., :1], 3, axis=2)
    elif planes in (3, 4):
        img = img[..., :3]
    else:
        raise ValueError(f"Unsupported PNG channel layout with {planes} planes for {path}")

    max_value = float((1 << bit_depth) - 1)
    return np.clip(img.astype(np.float32) / max_value, 0, 1).astype(np.float32)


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
        ret = self.extract_features(ret)
        return ret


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


class TxtSplitC5Dataset(TxtSplitTorchDataset):
    def __init__(self, split_txt, rgb_dir, wp_dir, transform=None, **kwargs):
        super().__init__(split_txt, rgb_dir, wp_dir, transform, **kwargs)
        self.bin_num = 64
        self.boundary_value = 2
        u_coord, v_coord = self.get_uv_coord(self.bin_num)
        self.coords_map = torch.concat([u_coord, v_coord], dim=0)

    def get_uv_coord(self, hist_size=64, tensor=True, normalize=False):
        u_coord, v_coord = np.meshgrid(
            np.arange(-(hist_size - 1) / 2, ((hist_size - 1) / 2) + 1),
            np.arange((hist_size - 1) / 2, (-(hist_size - 1) / 2) - 1, -1),
        )
        if normalize:
            u_coord = (u_coord + ((hist_size - 1) / 2)) / (hist_size - 1)
            v_coord = (v_coord + ((hist_size - 1) / 2)) / (hist_size - 1)
        if tensor:
            u_coord = torch.from_numpy(u_coord).to(dtype=torch.float32)
            u_coord = torch.unsqueeze(u_coord, dim=0)
            v_coord = torch.from_numpy(v_coord).to(dtype=torch.float32)
            v_coord = torch.unsqueeze(v_coord, dim=0)
        return u_coord, v_coord

    def extract_features(self, ret):
        _require_kornia()
        img = ret["input"]
        hist = compute_uv_histogram_torch(
            img,
            self.bin_num,
            self.boundary_value,
            channel_first=True,
        )
        hist = torch.unsqueeze(hist, dim=0)
        ret["input"] = hist

        edge_img = kornia.filters.sobel(img.unsqueeze(0)).squeeze()
        edge_hist = compute_uv_histogram_torch(
            edge_img, self.bin_num, self.boundary_value, channel_first=True
        )
        edge_hist = torch.unsqueeze(edge_hist, dim=0)
        ret["input"] = torch.cat([ret["input"], edge_hist], dim=0)
        ret["input"] = torch.cat([ret["input"], self.coords_map], dim=0)

        ret["target"] = ret["illum"]
        return ret
