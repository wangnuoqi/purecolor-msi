"""Train universal color/pattern relations from addv4 and addv5 scenes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from model import ARCHITECTURE, PatternRelation, make_group_ids

V4 = Path(__file__).resolve().parents[2] / "v4"
sys.path.insert(0, str(V4))
from maskpred.data import distributed_indices
from maskpred.distributed import init_nccl, primary_call


class MultiSourceDataset(Dataset):
    def __init__(self, rows, augment=False, seed=0):
        self.rows, self.augment, self.seed, self.epoch = rows, augment, seed, 0

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        item = self.rows[index]
        root, row = item["root"], item["row"]
        with Image.open(root / row["image_norm_srgb"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(root / row["instance_ids"]) as image:
            ids = np.asarray(image, dtype=np.int64).copy()
        if row.get("pattern_mask"):
            with Image.open(root / row["pattern_mask"]) as image:
                pattern = np.asarray(image.convert("L"), dtype=np.uint8).copy() > 0
        else:
            pattern = np.zeros(ids.shape, dtype=bool)
        if rgb.shape[:2] != ids.shape or pattern.shape != ids.shape:
            raise ValueError(f"Image/label size mismatch: {row['sample']}")
        if self.augment:
            digest = hashlib.sha256(
                f"{self.seed}:{self.epoch}:{item['kind']}:{row['sample']}".encode()).digest()
            if digest[0] & 1:
                rgb, ids, pattern = rgb[:, ::-1], ids[:, ::-1], pattern[:, ::-1]
            if digest[1] & 1:
                rgb, ids, pattern = rgb[::-1], ids[::-1], pattern[::-1]
        instance_ids = torch.from_numpy(ids.copy()).long()
        pattern_mask = torch.from_numpy(pattern.copy())
        return {"rgb": torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255,
                "groups": make_group_ids(instance_ids[None], pattern_mask[None])[0],
                "pattern_mask": pattern_mask}


def read_training_sources(base_manifest, pattern_manifest, fraction, split_seed):
    """Keep each addv4 scene and its addv5 variant on the same split side."""
    sources = ((Path(base_manifest).resolve(), "base"),
               (Path(pattern_manifest).resolve(), "pattern"))
    training, heldout = [], []
    for manifest, kind in sources:
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"sample", "split", "image_norm_srgb", "instance_ids"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest} must contain {sorted(required)}")
            if kind == "pattern" and not {"source_sample", "pattern_mask"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest} lacks pattern_mask or source_sample")
            for row in reader:
                if row["split"] != "train":
                    continue
                group = row["sample"] if kind == "base" else row["source_sample"]
                if not group:
                    raise ValueError(f"Missing source group for {row['sample']}")
                digest = hashlib.sha256(f"{split_seed}:{group}".encode()).digest()
                is_heldout = int.from_bytes(digest[:8], "big") / 2**64 < fraction
                item = {"root": manifest.parent, "row": row,
                        "source_group": group, "kind": kind}
                (heldout if is_heldout else training).append(item)
    if not training or not heldout:
        raise ValueError("Source-group holdout produced an empty split")
    return training, heldout


@torch.no_grad()
def validate(model, loader, device, pairs_per_class, negative_pairs_per_class):
    model.eval()
    total = count = 0.0
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        groups = batch["groups"].to(device, non_blocking=True)
        loss = model(rgb, groups, pairs_per_class,
                     negative_pairs_per_class)["loss"]
        total += float(loss) * len(rgb)
        count += len(rgb)
    if dist.is_initialized():
        totals = torch.tensor([total, count], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        total, count = totals.tolist()
    return total / count


def run(args):
    config_path = args.config.resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("architecture") != ARCHITECTURE or cfg.get("experiment") != "exp-f":
        raise ValueError("Expected the revised Exp-F config")
    resolve = lambda value: (config_path.parent / value).resolve() if not Path(value).is_absolute() else Path(value)
    base_manifest = resolve(cfg["base_train_manifest"])
    pattern_manifest = resolve(cfg["pattern_train_manifest"])
    fraction = cfg["relation_validation_fraction"]
    if not 0 < fraction < 1:
        raise ValueError("relation_validation_fraction must be between 0 and 1")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    device = init_nccl() if distributed else torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    if cfg["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by WORLD_SIZE")
    local_batch = cfg["batch_size"] // world
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    training, heldout = read_training_sources(
        base_manifest, pattern_manifest, fraction, cfg["split_seed"])
    train_ds = MultiSourceDataset(training, augment=True, seed=seed)
    val_ds = MultiSourceDataset(heldout, augment=False, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=local_batch,
        sampler=distributed_indices(len(val_ds), 0, 0, rank, world, shuffle=False),
        num_workers=cfg["workers"], pin_memory=device.type == "cuda")
    model = PatternRelation(cfg["embedding_dim"], cfg["branch_width"],
                            cfg["pair_hidden"]).to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg["amp"])
    output = args.output.resolve()

    def initialize_output():
        if output.exists():
            raise FileExistsError(f"Output exists: {output}")
        output.mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps({
            "train_samples": [item["row"]["sample"] for item in training],
            "validation_samples": [item["row"]["sample"] for item in heldout],
            "base_manifest_sha256": hashlib.sha256(base_manifest.read_bytes()).hexdigest(),
            "pattern_manifest_sha256": hashlib.sha256(pattern_manifest.read_bytes()).hexdigest()
        }, indent=2) + "\n")
        print(f"Train {len(training)} / validation {len(heldout)}, "
              f"pattern train {sum(x['kind'] == 'pattern' for x in training)}, "
              f"global batch={cfg['batch_size']}, positive pairs={cfg['pairs_per_class']}, "
              f"negative pairs={cfg['negative_pairs_per_class']}",
              flush=True)
    primary_call(initialize_output)
    best = float("inf")
    for epoch in range(cfg["epochs"]):
        train_ds.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_size=local_batch,
            sampler=distributed_indices(len(train_ds), seed, epoch, rank, world),
            num_workers=cfg["workers"], pin_memory=device.type == "cuda")
        model.train(); total = seen = 0.0
        with model.join() if distributed else nullcontext():
            for batch in tqdm(loader, desc=f"Epoch {epoch + 1}/{cfg['epochs']}", disable=rank != 0):
                rgb = batch["rgb"].to(device, non_blocking=True)
                groups = batch["groups"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,
                                    enabled=device.type == "cuda" and cfg["amp"]):
                    loss = model(rgb, groups, cfg["pairs_per_class"],
                                 cfg["negative_pairs_per_class"])["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer); scaler.update()
                total += float(loss.detach()) * len(rgb); seen += len(rgb)
        if distributed:
            totals = torch.tensor([total, seen], dtype=torch.float64, device=device)
            dist.all_reduce(totals); total, seen = totals.tolist()
        raw_model = model.module if distributed else model
        val_loss = validate(raw_model, val_loader, device, cfg["pairs_per_class"],
                            cfg["negative_pairs_per_class"])
        record = {"epoch": epoch + 1, "train_loss": total / seen,
                  "validation_loss": val_loss}
        improved = val_loss < best

        def save_epoch():
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            checkpoint = {"architecture": ARCHITECTURE, "experiment": "exp-f",
                          "epoch": epoch + 1, "model": raw_model.state_dict(),
                          "config": cfg, "validation_loss": val_loss,
                          "world_size": world}
            torch.save(checkpoint, output / "latest.pt")
            if improved:
                torch.save(checkpoint, output / "best.pt")
            print(json.dumps(record), flush=True)
        primary_call(save_epoch)
        if improved:
            best = val_loss
    if distributed:
        dist.destroy_process_group()


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config_exp_f.json")
    parser.add_argument("--output", type=Path,
                        default=root / "runs/exp-f-multiscale-pattern-groups")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
