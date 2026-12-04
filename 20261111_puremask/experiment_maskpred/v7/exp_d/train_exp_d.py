"""Train a learned raw/Bilateral relation fusion from pretrained V6 B and V7 C."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent
V5 = ROOT.parents[1] / "v5"
sys.path.insert(0, str(V7))
sys.path.insert(0, str(V5 / "exp_b"))
sys.path.insert(0, str(V5 / "common"))
sys.path.insert(0, str(V5.parent / "v4"))
from exp_d.model import (ARCHITECTURE, V6_B_ARCHITECTURE,
                         DualBranchRelation)
from train_exp_b import build_dataset
from uv_residual import (pixel_uv, relation_counts, sample_instance_references,
                         uv_instance_relation_loss)

V6_B_EXPERIMENT = V5.parent / "v6/exp_b/runs/exp-b-addv6-multiscale-1-3/best.pt"
V7_C_ARCHITECTURE = "v7_c_uv_1x1_bilateral_v1"
V7_C_EXPERIMENT = "exp-c"


class DualViewDataset(Dataset):
    """Load the raw sample and matching bilateral image with identical flips."""

    def __init__(self, base_dataset, filtered_dir: Path):
        self.base = base_dataset
        self.filtered_dir = filtered_dir.resolve()
        self.rows = self.base.rows

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __getitem__(self, index):
        item = self.base[index]
        row = self.rows[index]
        filtered_path = self.filtered_dir / f"{row['sample']}.png"
        with Image.open(filtered_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        if self.base.augment:
            digest = hashlib.sha256(
                f"{self.base.seed}:{self.base.epoch}:{row['sample']}".encode()).digest()
            if digest[0] & 1:
                rgb = rgb[:, ::-1]
            if digest[1] & 1:
                rgb = rgb[::-1]
        item["rgb_bilateral"] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        if item["rgb_bilateral"].shape != item["rgb"].shape:
            raise ValueError(f"Raw/bilateral shape mismatch: {row['sample']}")
        return item


def load_pretrained(path: Path, expected_architecture: str,
                    expected_experiment: str, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if (checkpoint.get("architecture") != expected_architecture or
            checkpoint.get("experiment") != expected_experiment):
        raise ValueError(f"Unexpected initialization checkpoint: {path}")
    return checkpoint


def split_datasets(train_dataset, validation_dataset, config):
    fraction = config["relation_validation_fraction"]
    if config.get("relation_validation_split") != "source_hash":
        raise ValueError("Exp-D uses the shared source_hash relation holdout")
    seed = config["split_seed"]
    held_rows, train_rows = [], []
    for row in train_dataset.rows:
        source_sample = row.get("source_sample")
        if not source_sample:
            raise ValueError("source_hash split requires source_sample")
        digest = hashlib.sha256(f"{seed}:{source_sample}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64
        (held_rows if value < fraction else train_rows).append(row)
    if not held_rows or not train_rows:
        raise ValueError("source_hash split produced an empty partition")
    train_dataset.rows[:] = train_rows
    validation_dataset.rows[:] = held_rows


@torch.no_grad()
def evaluate(model, loader, device, color_space, amp):
    model.eval()
    names = ("b", "c", "fused")
    counts = {name: torch.zeros(4, dtype=torch.float64, device=device)
              for name in names}
    losses = {name: torch.zeros(2, dtype=torch.float64, device=device)
              for name in names}
    for batch in tqdm(loader, desc="Relation validation",
                      disable=dist.get_rank() != 0 if dist.is_initialized() else False):
        raw = batch["rgb"].to(device, non_blocking=True)
        bilateral = batch["rgb_bilateral"].to(device, non_blocking=True)
        ids = batch["instance_ids"].to(device, non_blocking=True)
        refs, refs_valid = sample_instance_references(ids)
        inputs = (pixel_uv(raw, color_space), pixel_uv(bilateral, color_space))
        with torch.autocast(device_type=device.type,
                            enabled=amp and device.type == "cuda"):
            output = model(inputs, refs, refs_valid)
        valid = torch.ones_like(ids[:, None], dtype=torch.bool)
        for name, key in (("b", "b_relation_logits"),
                          ("c", "c_relation_logits"),
                          ("fused", "fused_relation_logits")):
            logits = output[key]
            losses[name] += torch.tensor([
                float(uv_instance_relation_loss(logits, refs, ids, valid, refs_valid)) * len(raw),
                len(raw)], dtype=torch.float64, device=device)
            counts[name] += relation_counts(logits, refs, ids, refs_valid)
    results = {}
    for name in names:
        if dist.is_initialized():
            dist.all_reduce(counts[name])
            dist.all_reduce(losses[name])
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


def run(args):
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected architecture {ARCHITECTURE}")
    resolve = lambda key: ((config_path.parent / config[key]).resolve()
                           if not Path(config[key]).is_absolute()
                           else Path(config[key]))
    train_csv = resolve("train_csv")
    filtered_dir = resolve("filtered_image_dir")
    if not train_csv.is_file() or not filtered_dir.is_dir():
        raise FileNotFoundError("Exp-D raw manifest or bilateral image directory is missing")

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        from maskpred.distributed import init_nccl
        device = init_nccl()
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        rank, world = 0, 1
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must divide evenly across ranks")
    random.seed(config["seed"] + rank)
    np.random.seed(config["seed"] + rank)
    torch.manual_seed(config["seed"] + rank)

    b_checkpoint_path = resolve("initial_v6_b_checkpoint")
    c_checkpoint_path = resolve("initial_v7_c_checkpoint")
    b_checkpoint = load_pretrained(b_checkpoint_path, V6_B_ARCHITECTURE,
                                   "exp-b", device)
    c_checkpoint = load_pretrained(c_checkpoint_path, V7_C_ARCHITECTURE,
                                   V7_C_EXPERIMENT, device)
    if b_checkpoint["epoch"] != 50 or c_checkpoint["epoch"] != 98:
        raise ValueError("Exp-D initializes from the selected V6 B@50 and V7 C@98 checkpoints")

    base_train = build_dataset(train_csv, "train", config["image_column"],
                               True, True, config["seed"], validate_files=False)
    base_validation = build_dataset(train_csv, "train", config["image_column"],
                                    False, False, config["seed"], validate_files=False)
    train_dataset = DualViewDataset(base_train, filtered_dir)
    validation_dataset = DualViewDataset(base_validation, filtered_dir)
    split_datasets(train_dataset, validation_dataset, config)

    from maskpred.data import distributed_indices
    validation_sampler = distributed_indices(len(validation_dataset), 0, 0,
                                             rank, world, shuffle=False)
    validation_loader = DataLoader(
        validation_dataset, batch_size=config["batch_size"] // world,
        sampler=validation_sampler, num_workers=config["workers"],
        pin_memory=device.type == "cuda")

    model = DualBranchRelation(config["embedding_dim"], config["hidden"])
    model.load_pretrained_branches(b_checkpoint, c_checkpoint)
    model.to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index])
    raw_model = model.module if distributed else model
    optimizer = torch.optim.AdamW([
        {"params": list(raw_model.b_branch.parameters()) +
                    list(raw_model.c_branch.parameters()),
         "lr": config["branch_learning_rate"]},
        {"params": list(raw_model.fusion_embedding.parameters()) +
                    list(raw_model.fusion_pair.parameters()),
         "lr": config["fusion_learning_rate"]},
    ], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=config["amp"] and device.type == "cuda")

    output = (Path(args.output).resolve() if args.output else
              resolve("output_dir"))
    from maskpred.distributed import primary_call
    def initialize_output():
        output.mkdir(parents=True, exist_ok=True)
        if any((output / name).exists()
               for name in ("latest.pt", "history.jsonl")):
            raise FileExistsError(f"Output already has a run: {output}")
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        split = {
            "train_samples": [row["sample"] for row in train_dataset.rows],
            "relation_validation_samples": [row["sample"] for row in validation_dataset.rows],
            "train_manifest_sha256": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
            "v6_b_checkpoint_sha256": hashlib.sha256(b_checkpoint_path.read_bytes()).hexdigest(),
            "v7_c_checkpoint_sha256": hashlib.sha256(c_checkpoint_path.read_bytes()).hexdigest(),
        }
        (output / "data_split.json").write_text(json.dumps(split, indent=2) + "\n")
        print(f"Exp-D: train={len(train_dataset)}, heldout={len(validation_dataset)}, "
              f"batch={config['batch_size']}, workers/rank={config['workers']}",
              flush=True)
    primary_call(initialize_output)

    best_accuracy = -1.
    history_path = output / "history.jsonl"
    for epoch in range(config["epochs"]):
        train_dataset.set_epoch(epoch)
        sampler = distributed_indices(len(train_dataset), config["seed"],
                                      epoch, rank, world)
        loader = DataLoader(
            train_dataset, batch_size=config["batch_size"] // world,
            sampler=sampler, num_workers=config["workers"],
            pin_memory=device.type == "cuda")
        model.train()
        loss_sum = 0.
        sample_count = 0
        for batch in tqdm(loader, desc=f"Exp-D epoch {epoch + 1}/{config['epochs']}",
                          disable=rank != 0):
            raw = batch["rgb"].to(device, non_blocking=True)
            bilateral = batch["rgb_bilateral"].to(device, non_blocking=True)
            ids = batch["instance_ids"].to(device, non_blocking=True)
            refs, refs_valid = sample_instance_references(ids)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                enabled=config["amp"] and device.type == "cuda"):
                inputs = (pixel_uv(raw, config["input_color_space"]),
                          pixel_uv(bilateral, config["input_color_space"]))
                result = model(inputs, refs, refs_valid)
                valid = torch.ones_like(ids[:, None], dtype=torch.bool)
                fused_loss = uv_instance_relation_loss(
                    result["fused_relation_logits"], refs, ids, valid, refs_valid)
                b_loss = uv_instance_relation_loss(
                    result["b_relation_logits"], refs, ids, valid, refs_valid)
                c_loss = uv_instance_relation_loss(
                    result["c_relation_logits"], refs, ids, valid, refs_valid)
                loss = fused_loss + config["branch_loss_weight"] * (b_loss + c_loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(raw)
            sample_count += len(raw)
        if distributed:
            totals = torch.tensor([loss_sum, sample_count], dtype=torch.float64,
                                  device=device)
            dist.all_reduce(totals)
            loss_sum, sample_count = totals.tolist()
        model.eval()
        metrics = evaluate(raw_model, validation_loader, device,
                           config["input_color_space"], config["amp"])
        record = {"epoch": epoch + 1,
                  "train_loss": loss_sum / max(1, sample_count),
                  "relation_validation": metrics,
                  "timestamp": time.time()}

        def save_epoch():
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            checkpoint = {
                "architecture": ARCHITECTURE,
                "experiment": "exp-d",
                "epoch": epoch + 1,
                "uv_model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": config,
                "world_size": world,
                "global_batch_size": config["batch_size"],
                "relation_validation": metrics,
                "initial_v6_b_checkpoint": str(b_checkpoint_path),
                "initial_v7_c_checkpoint": str(c_checkpoint_path),
            }
            for name in ("latest.pt",):
                temporary = output / f"{name}.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / name)
            accuracy = metrics["fused"]["balanced_accuracy"]
            if accuracy > best_accuracy:
                temporary = output / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "best.pt")
            print(json.dumps(record), flush=True)
        primary_call(save_epoch)
        best_accuracy = max(best_accuracy, metrics["fused"]["balanced_accuracy"])
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_exp_d.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
