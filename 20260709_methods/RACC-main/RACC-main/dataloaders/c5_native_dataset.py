import json
from pathlib import Path

import numpy as np
import torch

from models.c5.ops import (
    compute_edges,
    compute_histogram,
    get_hist_boundary,
    get_hist_colors,
    get_uv_coord,
    read_image,
    resize_image,
    rgb_to_uv,
    to_tensor,
)

from .txt_split_index import collect_txt_split_records


class TxtSplitC5NativeDataset(torch.utils.data.Dataset):
    def __init__(self, split_txt, rgb_dir, wp_dir, transform=None, **kwargs):
        self.records = collect_txt_split_records(split_txt, rgb_dir, wp_dir)
        # Native C5 owns its preprocessing path; keep the arg for API compatibility.
        self.transform = transform
        self.input_size = 64
        self.image_size = [384, 256]
        self.hist_boundary = get_hist_boundary()

        u_coord, v_coord = get_uv_coord(
            self.input_size, tensor=False, normalize=True
        )
        self.u_coord = np.expand_dims(u_coord, axis=-1)
        self.v_coord = np.expand_dims(v_coord, axis=-1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        img = read_image(str(record.rgb_path))
        img = resize_image(img, self.image_size)
        illum = np.load(record.wp_path).astype(np.float32)

        histogram = self._load_or_compute_histogram(Path(record.rgb_path), img)
        histogram = np.concatenate([histogram, self.u_coord, self.v_coord], axis=-1)

        return {
            "scene_name": record.sample_id,
            "img": img.astype(np.float32),
            "input": to_tensor(histogram).to(dtype=torch.float32),
            "illum": torch.from_numpy(illum).float(),
            "target": torch.from_numpy(illum).float(),
        }

    def _load_or_compute_histogram(self, rgb_path: Path, img: np.ndarray) -> np.ndarray:
        histogram_path = rgb_path.with_name(rgb_path.stem + "_histogram.npy")
        if histogram_path.exists():
            return np.load(histogram_path, allow_pickle=False)

        histogram = np.zeros((self.input_size, self.input_size, 2), dtype=np.float32)
        valid_chroma_rgb, valid_colors_rgb = get_hist_colors(img, rgb_to_uv)
        histogram[:, :, 0] = compute_histogram(
            valid_chroma_rgb,
            self.hist_boundary,
            self.input_size,
            rgb_input=valid_colors_rgb,
        )

        edge_img = compute_edges(img)
        valid_chroma_edges, valid_colors_edges = get_hist_colors(edge_img, rgb_to_uv)
        histogram[:, :, 1] = compute_histogram(
            valid_chroma_edges,
            self.hist_boundary,
            self.input_size,
            rgb_input=valid_colors_edges,
        )

        np.save(histogram_path, histogram)
        return histogram
