import os

import numpy as np
import torch

from models import *
from models.c5.ops import (
    compute_edges,
    compute_histogram,
    get_hist_boundary,
    get_hist_colors,
    get_uv_coord,
    resize_image,
    rgb_to_uv,
    to_tensor,
)
from utils import *

model = None
model_device = None

__all__ = ["c5_native"]


def _resolve_device(opt):
    if hasattr(opt, "device"):
        return torch.device(
            opt.device
            if opt.device.startswith("cuda") and torch.cuda.is_available()
            else "cpu"
        )
    return torch.device("cpu")


def _prepare_native_features(img):
    if torch.is_tensor(img):
        img = img.detach().cpu().float().numpy()
        if img.ndim == 3 and img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
    else:
        img = np.asarray(img, dtype=np.float32)

    img = resize_image(img, [384, 256]).astype(np.float32)

    histogram = np.zeros((64, 64, 2), dtype=np.float32)
    hist_boundary = get_hist_boundary()
    valid_chroma_rgb, valid_colors_rgb = get_hist_colors(img, rgb_to_uv)
    histogram[:, :, 0] = compute_histogram(
        valid_chroma_rgb, hist_boundary, 64, rgb_input=valid_colors_rgb
    )

    edge_img = compute_edges(img)
    valid_chroma_edges, valid_colors_edges = get_hist_colors(edge_img, rgb_to_uv)
    histogram[:, :, 1] = compute_histogram(
        valid_chroma_edges, hist_boundary, 64, rgb_input=valid_colors_edges
    )

    u_coord, v_coord = get_uv_coord(64, tensor=False, normalize=True)
    histogram = np.concatenate(
        [
            histogram,
            np.expand_dims(u_coord, axis=-1),
            np.expand_dims(v_coord, axis=-1),
        ],
        axis=-1,
    )
    return to_tensor(histogram).unsqueeze(0).float()


def c5_native(inputs: dict, **kwargs) -> np.ndarray:
    global model, model_device
    assert "opt" in kwargs, "opt not found in kwargs"
    opt = kwargs["opt"]
    img = inputs["input"]
    if opt.ckpt is not None:
        model_path = opt.ckpt
    else:
        model_path = os.path.join(opt.checkpoint_path, opt.model_name, "best.ckpt")
    device = _resolve_device(opt)
    if model is None or model_device != str(device):
        model = C5Native().to(device)
        load_ckpt(model, model_path)
        model.eval()
        model_device = str(device)
    img_feature = _prepare_native_features(img).to(device)
    with torch.no_grad():
        pred_color = model.inference(img_feature)
    pred_color = pred_color.squeeze().detach().cpu().numpy()
    return pred_color
