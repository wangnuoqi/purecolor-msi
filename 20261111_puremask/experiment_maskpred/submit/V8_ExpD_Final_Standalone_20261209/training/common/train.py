"""Distributed V8 branch and frozen learned-gate training."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
from .data import FILTER, DualViewDataset, split_rows
from .distributed import close, indices, initialize, primary_call, rank, world_size
from .model import (ARCHITECTURE, V6_B_ARCHITECTURE, V7_C_ARCHITECTURE,
                    ContextUVRelation, FrozenGateRelation, UVRelation, load_branch_checkpoints,
                    pixel_uv, relation_counts, sample_instance_references,
                    uv_instance_relation_loss)


BRANCHES = {"b": (V6_B_ARCHITECTURE, ContextUVRelation),
            "c": (V7_C_ARCHITECTURE, UVRelation)}
REFERENCE_SAMPLING = "instance_centroid_3x3_mean"


def validate_resume_sampling(state):
    if state.get("reference_sampling") != REFERENCE_SAMPLING:
        raise ValueError("Resume checkpoint sampling differs")


def resolve(config_path, value):
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_loader(dataset, config, *, rank_id, world, epoch, shuffle,
                  equalize=False):
    sampler = indices(len(dataset), config["seed"], epoch, rank_id, world,
                      shuffle=shuffle, equalize=equalize)
    return DataLoader(dataset, batch_size=config["batch_size"] // world,
                      sampler=sampler, num_workers=config["workers"],
                      pin_memory=False)


def rgb_means_to_uv(reference_rgb_means):
    reference_rgb = reference_rgb_means.permute(0, 2, 1).unsqueeze(-1)
    reference_uv = pixel_uv(reference_rgb)
    return reference_uv.squeeze(-1).transpose(1, 2)


def relation_outputs(model, batch, device, config, references, reference_valid, branch,
                     reference_rgb_means):
    raw = batch["rgb"].to(device, non_blocking=True)
    raw_uv = pixel_uv(raw)
    with torch.autocast(device_type=device.type,
                        enabled=config["amp"] and device.type == "cuda"):
        if branch:
            reference_uv = rgb_means_to_uv(reference_rgb_means[0])
            return {branch: model(raw_uv, references, reference_uv=reference_uv)}
        bilateral = batch["rgb_bilateral"].to(device, non_blocking=True)
        reference_uv_views = tuple(rgb_means_to_uv(view) for view in reference_rgb_means)
        result = model((raw_uv, pixel_uv(bilateral)), references, reference_valid,
                       reference_uv_views=reference_uv_views)
        return {name: result[f"{name}_relation_logits"] for name in ("b", "c", "fused")}


@torch.no_grad()
def evaluate(model, loader, device, config, branch):
    model.eval()
    names = (branch,) if branch else ("b", "c", "fused")
    counts = {name: torch.zeros(4, dtype=torch.float64, device=device)
              for name in names}
    losses = {name: torch.zeros(2, dtype=torch.float64, device=device)
              for name in names}
    for batch in tqdm(loader, desc="Relation validation", disable=rank() != 0):
        ids = batch["instance_ids"].to(device, non_blocking=True)
        rgb_views = [batch["rgb"].to(device, non_blocking=True)]
        if not branch:
            rgb_views.append(batch["rgb_bilateral"].to(device, non_blocking=True))
        references, reference_valid, reference_rgb_means = sample_instance_references(
            ids, *rgb_views)
        outputs = relation_outputs(model, batch, device, config, references,
                                   reference_valid, branch, reference_rgb_means)
        valid = torch.ones_like(ids[:, None], dtype=torch.bool)
        for name, logits in outputs.items():
            loss = uv_instance_relation_loss(
                logits, references, ids, valid, reference_valid)
            losses[name] += torch.tensor([float(loss) * len(ids), len(ids)],
                                         dtype=torch.float64, device=device)
            counts[name] += relation_counts(logits, references, ids, reference_valid)
    if dist.is_initialized():
        for name in names:
            dist.all_reduce(counts[name])
            dist.all_reduce(losses[name])
    results = {}
    for name in names:
        same, different, same_pass, different_pass = counts[name].tolist()
        same_recall = same_pass / same if same else 0.
        different_recall = 1. - different_pass / different if different else 0.
        results[name] = {
            "loss": float(losses[name][0] / losses[name][1].clamp_min(1)),
            "same_pair_recall": same_recall,
            "different_pair_recall": different_recall,
            "different_pair_false_pass_rate": 1. - different_recall,
            "balanced_accuracy": .5 * (same_recall + different_recall),
        }
    return results


def validate_config(config, branch):
    if config.get("sampling") != REFERENCE_SAMPLING:
        raise ValueError(f"Expected sampling={REFERENCE_SAMPLING}")
    architecture = BRANCHES[branch][0] if branch else ARCHITECTURE
    branch_experiments = {"b": ("exp-a-b", "exp-c-b", "exp-d-b"),
                          "c": ("exp-a-c", "exp-c-c", "exp-d-c")}
    expected_experiments = (branch_experiments[branch] if branch else
                            ("exp-a", "exp-b-gate", "exp-c-gate", "exp-d-gate"))
    experiment = config.get("experiment")
    if (config.get("architecture"), config.get("experiment")) != (architecture, experiment):
        raise ValueError(f"Expected one of {expected_experiments} with architecture {architecture}")
    if experiment not in expected_experiments:
        raise ValueError(f"Expected one of {expected_experiments} with architecture {architecture}")
    if branch:
        if (config.get("image_column") not in ("image_norm_srgb", "image_grayworld_norm_srgb")
                or not config.get("image_dir")):
            raise ValueError("Branch training requires an sRGB manifest column and an input directory")
    elif config.get("filtered_image_dir"):
        allowed_columns = ("image_norm_srgb", "image_grayworld_norm_srgb")
        if config.get("image_column") not in allowed_columns or not config.get("image_dir"):
            raise ValueError("The paired gate requires a supported sRGB column and input directory")
    elif config.get("image_column") != "image_norm_srgb" or config.get("bilateral_filter") != FILTER:
        raise ValueError("The existing gate configuration requires norm_srgb and bilateral inputs")
    if config["batch_size"] < 1 or config["workers"] < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")


def run(args):
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    branch = getattr(args, "branch", None)
    validate_config(config, branch)
    manifest = resolve(config_path, config["train_csv"])
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    device = initialize(args.device)
    current_rank, world = rank(), world_size()
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by world_size")
    seed = config["seed"] + current_rank
    random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)

    embedding_dim, hidden = config["embedding_dim"], config["hidden"]
    branch_metadata = {}
    paired = bool(config.get("filtered_image_dir")) and not branch
    if branch:
        model = BRANCHES[branch][1](embedding_dim, hidden)
    else:
        b_key, c_key = (("initial_b_checkpoint", "initial_c_checkpoint") if paired
                        else ("initial_v6_b_checkpoint", "initial_v7_c_checkpoint"))
        b_path = resolve(config_path, config[b_key])
        c_path = resolve(config_path, config[c_key])
        b_checkpoint, c_checkpoint = load_branch_checkpoints(b_path, c_path, retrained=paired)
        if (b_checkpoint["config"]["embedding_dim"], b_checkpoint["config"]["hidden"]) != (embedding_dim, hidden):
            raise ValueError("Configured model dimensions do not match pretrained branches")
        model = FrozenGateRelation(embedding_dim, hidden, config.get("reference_count", 64))
        model.load_pretrained_branches(b_checkpoint, c_checkpoint)
        branch_metadata = {"b_checkpoint": str(b_path), "c_checkpoint": str(c_path),
                           "b_checkpoint_sha256": checkpoint_hash(b_path),
                           "c_checkpoint_sha256": checkpoint_hash(c_path)}

    image_dir = resolve(config_path, config["image_dir"]) if branch or paired else None
    filtered_dir = resolve(config_path, config["filtered_image_dir"]) if paired else None
    dataset_args = {"seed": config["seed"], "image_column": config["image_column"],
                    "image_dir": image_dir, "filtered_dir": filtered_dir}
    all_rows = DualViewDataset(manifest, augment=False, **dataset_args).rows
    train_rows, validation_rows = split_rows(
        all_rows, config["relation_validation_fraction"], config["split_seed"])
    train_dataset = DualViewDataset(manifest, augment=True, rows=train_rows,
                                    validate_files=False, **dataset_args)
    validation_dataset = DualViewDataset(manifest, augment=False, rows=validation_rows,
                                         validate_files=False, **dataset_args)

    model.to(device)
    distributed = world > 1
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index],
                                        broadcast_buffers=False)
    raw_model = model.module if distributed else model
    parameters = list(raw_model.parameters() if branch else raw_model.gate.parameters())
    optimizer = torch.optim.AdamW(parameters,
                                  lr=config["learning_rate" if branch else "gate_learning_rate"],
                                  weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=config["amp"] and device.type == "cuda")
    output = Path(args.output).resolve() if args.output else resolve(config_path, config["output_dir"])
    history_path = output / "history.jsonl"
    manifest_hash = checkpoint_hash(manifest)

    def initialize_output():
        if args.overwrite and output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=True)
        latest = output / "latest.pt"
        if args.resume:
            if not latest.is_file():
                raise FileNotFoundError(f"Cannot resume without {latest}")
            return
        if latest.exists() or (output / "best.pt").exists() or history_path.exists():
            raise FileExistsError(f"Output already contains a run: {output}")
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        split_record = {
            "train_samples": [row["sample"] for row in train_rows],
            "relation_validation_samples": [row["sample"] for row in validation_rows],
            "manifest_sha256": manifest_hash,
            **branch_metadata,
        }
        (output / "data_split.json").write_text(json.dumps(split_record, indent=2) + "\n")
    primary_call(initialize_output)
    start_epoch, best_accuracy = 0, -1.
    if args.resume:
        latest = output / "latest.pt"
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if (state.get("architecture"), state.get("experiment")) != (config["architecture"], config["experiment"]):
            raise ValueError("Resume checkpoint architecture differs")
        validate_resume_sampling(state)
        if state.get("world_size") != world or state.get("global_batch_size") != config["batch_size"]:
            raise ValueError("Resume checkpoint world size or batch size differs")
        if any(state.get(key) != value for key, value in branch_metadata.items()
               if key.endswith("_sha256")):
            raise ValueError("Resume branch checkpoints differ from the saved run")
        if state.get("manifest_sha256") != manifest_hash:
            raise ValueError("Resume manifest differs from the saved run")
        if state.get("config") != config:
            raise ValueError("Resume config differs from the saved run")
        raw_model.load_state_dict(state["uv_model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state.get("scaler", {}))
        start_epoch = state["epoch"]
        best_accuracy = state["best_accuracy"]

    for epoch in range(start_epoch, config["epochs"]):
        epoch_seed = config["seed"] + epoch * world + current_rank
        torch.random.default_generator.manual_seed(epoch_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(epoch_seed)
        train_dataset.set_epoch(epoch)
        loader = create_loader(train_dataset, config,
                               rank_id=current_rank, world=world, epoch=epoch,
                               shuffle=True, equalize=True)
        model.train()
        loss_sum = 0.
        sample_count = 0
        for batch in tqdm(loader, desc=f"Exp-A epoch {epoch + 1}/{config['epochs']}",
                          disable=current_rank != 0):
            ids = batch["instance_ids"].to(device, non_blocking=True)
            rgb_views = [batch["rgb"].to(device, non_blocking=True)]
            if not branch:
                rgb_views.append(batch["rgb_bilateral"].to(device, non_blocking=True))
            references, reference_valid, reference_rgb_means = sample_instance_references(
                ids, *rgb_views)
            optimizer.zero_grad(set_to_none=True)
            outputs = relation_outputs(model, batch, device, config, references,
                                       reference_valid, branch, reference_rgb_means)
            valid = torch.ones_like(ids[:, None], dtype=torch.bool)
            loss = uv_instance_relation_loss(outputs[branch or "fused"],
                                             references, ids, valid, reference_valid)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(ids)
            sample_count += len(ids)
        if dist.is_initialized():
            totals = torch.tensor([loss_sum, sample_count], dtype=torch.float64, device=device)
            dist.all_reduce(totals)
            loss_sum, sample_count = totals.tolist()

        validation_loader = create_loader(
            validation_dataset, config, rank_id=current_rank,
            world=world, epoch=0, shuffle=False)
        metrics = evaluate(raw_model, validation_loader, device, config, branch)
        record = {"epoch": epoch + 1,
                  "train_loss": loss_sum / max(1, sample_count),
                  "relation_validation": metrics, "timestamp": time.time()}
        accuracy = metrics[branch or "fused"]["balanced_accuracy"]

        def save_epoch():
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            checkpoint = {
                "architecture": config["architecture"], "experiment": config["experiment"],
                "epoch": epoch + 1, "uv_model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "config": config, "world_size": world,
                "global_batch_size": config["batch_size"],
                "relation_validation": metrics,
                "reference_sampling": REFERENCE_SAMPLING,
                **branch_metadata,
                "best_accuracy": max(best_accuracy, accuracy),
                "manifest_sha256": manifest_hash,
            }
            for filename in ("latest.pt",):
                temporary = output / f"{filename}.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / filename)
            if accuracy > best_accuracy:
                temporary = output / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "best.pt")
            print(json.dumps(record), flush=True)

        primary_call(save_epoch)
        best_accuracy = max(best_accuracy, accuracy)


def main(default_config=None, default_branch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=BRANCHES, default=default_branch,
                        help="Train one branch from scratch")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the selected run directory and train from scratch")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together")
    if args.config is None:
        if default_config is not None:
            args.config = default_config
        else:
            suffix = f"_{args.branch}" if args.branch else ""
            args.config = ROOT.parent / "exp_a" / f"config_exp_a{suffix}.json"
    try:
        run(args)
    finally:
        close()


if __name__ == "__main__":
    main()
