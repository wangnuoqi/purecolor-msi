import torch
import numpy as np
from models import *
from utils import *
from params import *
import kornia

model = None
model_device = None

__all__ = ['fc4']


def _feature_select(img: torch.Tensor):
    return img

def _extract_features(img) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img).permute(2, 0, 1).float()
    else:
        img = img.float()
    img_feature = _feature_select(img)
    return img_feature.unsqueeze(0)


def _resolve_device(opt):
    if hasattr(opt, "device"):
        return torch.device(
            opt.device if opt.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        )
    return torch.device("cpu")


def fc4(inputs: dict, **kwargs) -> np.ndarray:
    assert "opt" in kwargs, "opt not found in kwargs"
    opt = kwargs["opt"]
    img = inputs['input']
    if opt.ckpt is not None:
        model_path = opt.ckpt
    else:
        model_path = os.path.join(opt.checkpoint_path, opt.model_name,
                                  'best.ckpt')
    global model, model_device
    device = _resolve_device(opt)
    if model is None or model_device != str(device):
        model = FC4().to(device)
        load_ckpt(model, model_path)
        model.eval()
        model_device = str(device)
    img_feature = _extract_features(img).to(device)
    with torch.no_grad():
        pred_color = model.inference(img_feature)
    pred_color = pred_color.squeeze().detach().cpu().numpy()
    return pred_color
