from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.v30.config_v30 import DEFAULT_EXPERIMENT_ROOT_V30, DEFAULT_MS_DIR_V30, DEFAULT_OFFICIAL_EPCC_CHECKPOINT_V30, DEFAULT_RGB_DIR_V30, DEFAULT_TEST_TXT_V30, DEFAULT_TRAIN_TXT_V30, DEFAULT_VAL_TXT_V30, DEFAULT_WP_DIR_V30  # noqa: E402
from experiments.v6.train_pcanet_v6 import angular_errors_radians, build_device, build_scheduler, radians_to_degrees, seed_everything, summarize_angular_errors_deg  # noqa: E402
from split_data import collect_sample_paths_from_ids, read_sample_ids_from_txt  # noqa: E402
from twobranch_cc.dataset import PureColorMSIColorConstancyDataset  # noqa: E402
from twobranch_cc.models.pca_codebook_cc_v30_reliable_fusion import PCACodebookColorConstancyV30ReliableFusion  # noqa: E402


DEFAULT_CONFIG = str(Path(__file__).with_name("train_pcanet_v30.yaml"))


@dataclass
class Config:
    rgb_dir: str = DEFAULT_RGB_DIR_V30; ms_dir: str = DEFAULT_MS_DIR_V30; wp_dir: str = DEFAULT_WP_DIR_V30
    train_txt: str = DEFAULT_TRAIN_TXT_V30; val_txt: str = DEFAULT_VAL_TXT_V30; test_txt: str = DEFAULT_TEST_TXT_V30
    experiment_root: str = DEFAULT_EXPERIMENT_ROOT_V30; official_epcc_checkpoint: str = DEFAULT_OFFICIAL_EPCC_CHECKPOINT_V30
    task_name: str = "pcanet_v30_proposal"; stage: str = "warmup"; fusion_mode: str = "risk_safe"; safe_feature_mode: str = "base"; proposal_checkpoint: str = ""
    epochs: int = 300; batch_size: int = 32; val_batch_size: int = 32; num_workers: int = 0; lr: float = 0.002; warmup_epochs: int = 5; min_lr_ratio: float = 0.1; seed: int = 42
    device: str = "cuda:0"; gpu_ids: tuple = (0,); patch_size: int = 32; v14_grid_height: int = 8; v14_grid_width: int = 8; v14_hidden_channels: int = 32; v14_blur_sigma: float = 1.0; residual_hidden_features: int = 16; gate_hidden_features: int = 32; gate_bias: float = -3.0; max_residual_norm: float = 0.20
    lambda_candidate: float = 1.0; lambda_final: float = 1.0; lambda_v14: float = 0.25; lambda_risk: float = 0.25; lambda_safe: float = 0.5; lambda_delta: float = 0.01
    risk_threshold_deg: float = 5.0; risk_temperature_deg: float = 1.0; safe_margin_deg: float = 0.2; safe_temperature_deg: float = 0.5


def make_risk_target(base_error, threshold_deg, temperature_deg):
    return torch.sigmoid((torch.rad2deg(base_error.detach()) - threshold_deg) / max(temperature_deg, 1e-6)).unsqueeze(1).detach()


def make_safe_target(base_error, candidate_error, margin_deg, temperature_deg):
    gain = torch.rad2deg(base_error.detach() - candidate_error.detach())
    return torch.sigmoid((gain - margin_deg) / max(temperature_deg, 1e-6)).unsqueeze(1).detach()


def compose_gate(risk_logit, safe_logit, fusion_mode):
    risk, safe = torch.sigmoid(risk_logit), torch.sigmoid(safe_logit)
    if fusion_mode == "risk_only": return risk
    if fusion_mode == "safe_only": return safe
    if fusion_mode == "risk_safe": return risk * safe
    raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")


def positive_weight(target):
    pos = (target >= 0.5).sum().float(); neg = target.numel() - pos
    return (neg / pos.clamp_min(1)).clamp_min(1)


def load_weights(model, path, device, allow_safe_head_mismatch=False):
    payload = torch.load(path, map_location=device, weights_only=False); state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    if set(state) != set(model.state_dict()):
        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    if not allow_safe_head_mismatch:
        model.load_state_dict(state, strict=True)
        return
    compatible = {key: value for key, value in state.items() if key in model.state_dict() and value.shape == model.state_dict()[key].shape}
    incompatible = set(state) - set(compatible)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if unexpected or any(not key.startswith("safe_head.") for key in missing) or any(not key.startswith("safe_head.") for key in incompatible):
        raise RuntimeError("Only safe_head shape changes may be ignored when loading action-aware V30.")


def build_model(config, device):
    model = PCACodebookColorConstancyV30ReliableFusion(config.official_epcc_checkpoint, (config.v14_grid_height, config.v14_grid_width), config.v14_hidden_channels, config.v14_blur_sigma, config.residual_hidden_features, config.gate_hidden_features, config.gate_bias, config.max_residual_norm, config.safe_feature_mode)
    if config.stage == "joint": load_weights(model, config.proposal_checkpoint, device, config.safe_feature_mode == "action")
    return model.to(device)


def loss(outputs, gt, config):
    base = angular_errors_radians(outputs["white_point_base"], gt).detach(); branch = angular_errors_radians(outputs["branch_white_point"], gt); candidate = angular_errors_radians(outputs["candidate_white_point"], gt)
    gate = compose_gate(outputs["risk_logit"], outputs["safe_logit"], config.fusion_mode)
    final_wp = F.normalize(outputs["white_point_base"] + gate * outputs["delta_wp"], p=2, dim=1, eps=1e-6)
    final = angular_errors_radians(final_wp, gt); risk_target = make_risk_target(base, config.risk_threshold_deg, config.risk_temperature_deg); safe_target = make_safe_target(base, candidate, config.safe_margin_deg, config.safe_temperature_deg)
    risk_bce = F.binary_cross_entropy_with_logits(outputs["risk_logit"], risk_target, pos_weight=positive_weight(risk_target).to(gt.device)); safe_bce = F.binary_cross_entropy_with_logits(outputs["safe_logit"], safe_target, pos_weight=positive_weight(safe_target).to(gt.device))
    if config.stage == "warmup": total = config.lambda_candidate * candidate.mean() + config.lambda_v14 * branch.mean() + config.lambda_delta * outputs["delta_wp"].norm(dim=1).mean()
    else: total = config.lambda_candidate * candidate.mean() + config.lambda_final * final.mean() + config.lambda_v14 * branch.mean() + config.lambda_risk * risk_bce + config.lambda_safe * safe_bce + config.lambda_delta * outputs["delta_wp"].norm(dim=1).mean()
    return {"total":total,"candidate":candidate.mean(),"final":final.mean(),"risk_bce":risk_bce,"safe_bce":safe_bce,"risk":outputs["risk"].mean(),"safe":outputs["safe"].mean(),"gate":gate.mean(),"final_wp":final_wp}


def loaders(c):
    ti,vi=read_sample_ids_from_txt(c.train_txt),read_sample_ids_from_txt(c.val_txt)
    if set(ti)&set(vi): raise RuntimeError("Train/val overlap")
    make=lambda ids,train: DataLoader(PureColorMSIColorConstancyDataset(collect_sample_paths_from_ids(ids,c.rgb_dir,c.ms_dir,c.wp_dir),c.patch_size,train,preserve_rgb_resolution=True),batch_size=c.batch_size if train else c.val_batch_size,shuffle=train,num_workers=c.num_workers)
    return make(ti,True),make(vi,False)


def epoch(model, loader, device, opt, c, train):
    sums={k:0. for k in ("total","candidate","final","risk_bce","safe_bce","risk","safe","gate")}; errors=[]; model.train(train)
    for batch in loader:
        rgb,ms,gt=(batch[k].to(device) for k in ("rgb","ms","white_point"))
        if train: opt.zero_grad()
        with torch.set_grad_enabled(train):
            out=model(rgb,ms); values=loss(out,gt,c)
            if train: values["total"].backward(); opt.step()
            else:
                selection_output = out["candidate_white_point"] if c.stage == "warmup" else values["final_wp"]
                errors.extend(torch.rad2deg(angular_errors_radians(selection_output,gt)).cpu().tolist())
        for k in sums:sums[k]+=float(values[k].item())
    result={k:v/max(1,len(loader)) for k,v in sums.items()}
    if not train: result["selection_deg"]=summarize_angular_errors_deg([x*torch.pi/180 for x in errors])["mean"]
    return result


def parser():
    p=argparse.ArgumentParser();p.add_argument("--config",default=DEFAULT_CONFIG)
    for name in ("rgb-dir","ms-dir","wp-dir","train-txt","val-txt","test-txt","experiment-root","official-epcc-checkpoint","task-name","proposal-checkpoint"):p.add_argument(f"--{name}",default=None)
    for name,typ in (("epochs",int),("batch-size",int),("val-batch-size",int),("num-workers",int),("lr",float),("warmup-epochs",int),("min-lr-ratio",float),("seed",int),("patch-size",int),("v14-hidden-channels",int),("v14-blur-sigma",float),("residual-hidden-features",int),("gate-hidden-features",int),("gate-bias",float),("max-residual-norm",float),("lambda-candidate",float),("lambda-final",float),("lambda-v14",float),("lambda-risk",float),("lambda-safe",float),("lambda-delta",float),("risk-threshold-deg",float),("risk-temperature-deg",float),("safe-margin-deg",float),("safe-temperature-deg",float)):p.add_argument(f"--{name}",type=typ,default=None)
    p.add_argument("--stage",choices=("warmup","joint"),default=None);p.add_argument("--fusion-mode",choices=("risk_only","safe_only","risk_safe"),default=None);p.add_argument("--safe-feature-mode",choices=("base","action"),default=None);p.add_argument("--device",default=None);p.add_argument("--gpu-ids",default=None);return p


def config(args):
    import yaml
    c=Config(); raw=yaml.safe_load(Path(args.config).read_text()) or {}
    for section in ("data","model","train","loss","runtime","output"):
        for k,v in raw.get(section,{}).items():
            if hasattr(c,k):setattr(c,k,v)
    for k,v in vars(args).items():
        if k not in {"config","gpu_ids"} and v is not None and hasattr(c,k):setattr(c,k,v)
    if args.gpu_ids is not None:c.gpu_ids=tuple(int(x) for x in args.gpu_ids.split(",") if x.strip())
    if c.stage=="joint" and not c.proposal_checkpoint:raise ValueError("joint stage requires --proposal-checkpoint")
    return c


def train(c):
    seed_everything(c.seed); device=build_device(c.device); tr,va=loaders(c); model=build_model(c,device); opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=c.lr); sched=build_scheduler(opt,c); directory=Path(c.experiment_root)/"models"/c.task_name;directory.mkdir(parents=True,exist_ok=True);best=float("inf")
    for i in range(c.epochs):
        tm=epoch(model,tr,device,opt,c,True);vm=epoch(model,va,device,opt,c,False);sched.step(); metric=vm["selection_deg"]*torch.pi/180; good=metric<best;best=min(best,metric);state=model.state_dict();torch.save(state,directory/f"{c.task_name}_last.pth");
        if good:torch.save(state,directory/f"{c.task_name}_best.pth")
        print(f"{c.stage} {c.fusion_mode} {i+1}/{c.epochs} val={vm['selection_deg']:.4f} candidate={radians_to_degrees(vm['candidate']):.4f} risk={vm['risk']:.3f} safe={vm['safe']:.3f} gate={vm['gate']:.3f}")
    (directory/"resolved_train_config.json").write_text(json.dumps(asdict(c),indent=2));return {"save_dir":str(directory),"best_val_deg":radians_to_degrees(best)}


if __name__=="__main__":print(train(config(parser().parse_args())))
