"""Train Exp-C on addv4, holding out source scenes for validation."""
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

from model import RegionColorNet

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v4"))
from maskpred.data import distributed_indices
from maskpred.distributed import init_nccl, primary_call


class SceneDataset(Dataset):
    def __init__(self, manifest: Path, rows: list[dict], augment: bool, seed: int):
        self.root = manifest.parent
        self.rows = rows
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        with Image.open(self.root / row["image_norm_srgb"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.root / row["instance_ids"]) as image:
            ids = np.asarray(image, dtype=np.int64).copy()
        if rgb.shape[:2] != ids.shape:
            raise ValueError(f"Image/ID shape mismatch: {row['sample']}")
        if self.augment:
            digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{row['sample']}".encode()).digest()
            if digest[0] & 1:
                rgb, ids = rgb[:, ::-1], ids[:, ::-1]
            if digest[1] & 1:
                rgb, ids = rgb[::-1], ids[::-1]
        return {"rgb": torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255,
                "ids": torch.from_numpy(ids.copy()).long()}


def read_split(manifest: Path, holdout_fraction: float, seed: int):
    train, validation = [], []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"sample", "source_sample", "image_norm_srgb", "instance_ids"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {sorted(required)}")
        for row in reader:
            if row["split"] != "train":
                continue
            slim = {key: row[key] for key in required}
            digest = hashlib.sha256(f"{seed}:{row['source_sample']}".encode()).digest()
            fraction = int.from_bytes(digest[:8], "big") / 2**64
            (validation if fraction < holdout_fraction else train).append(slim)
    if not train or not validation:
        raise ValueError("Both training and validation splits must be nonempty")
    return train, validation


@torch.no_grad()
def validate(model, loader, device, config):
    model.eval()
    total = local_total = pair_total = 0.
    count = 0
    rank = dist.get_rank() if dist.is_initialized() else 0
    for batch in tqdm(loader, desc="Validation", leave=False, disable=rank != 0):
        rgb, ids = batch["rgb"].to(device), batch["ids"].to(device)
        output = model(rgb, ids, True, config["edge_threshold"], config["min_region_area"])
        local, pair = output["local_loss"], output["relation_loss"]
        local_total += local.item() * len(rgb)
        pair_total += pair.item() * len(rgb)
        total += (local + config["relation_weight"] * pair).item() * len(rgb)
        count += len(rgb)
    if dist.is_initialized():
        totals = torch.tensor([total, local_total, pair_total, count],
                              dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        total, local_total, pair_total, count = totals.tolist()
    return {"loss": total / count, "local_loss": local_total / count,
            "relation_loss": pair_total / count}


def run(args):
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = (config_path.parent / config["train_manifest"]).resolve()
    output = args.output.resolve()
    train_rows, val_rows = read_split(manifest, config["holdout_fraction"], config["seed"])
    if not 0 <= config["edge_warmup_epochs"] < config["epochs"]:
        raise ValueError("edge_warmup_epochs must be less than epochs")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    device = init_nccl() if distributed else torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by world size")
    local_batch = config["batch_size"] // world
    train_ds = SceneDataset(manifest, train_rows, True, config["seed"])
    val_ds = SceneDataset(manifest, val_rows, False, config["seed"])
    val_loader = DataLoader(val_ds, batch_size=local_batch,
                            sampler=distributed_indices(len(val_ds), 0, 0, rank, world, False),
                            num_workers=config["workers"], pin_memory=device.type == "cuda")
    model = RegionColorNet(config["embedding_dim"]).to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["amp"])
    def initialize_output():
        if output.exists():
            raise FileExistsError(f"Output exists: {output}")
        output.mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps({
            "train_samples": [row["sample"] for row in train_rows],
            "validation_samples": [row["sample"] for row in val_rows],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}, indent=2) + "\n")
        print(f"Train {len(train_ds)} / validation {len(val_ds)} on {world} process(es), "
              f"global batch {config['batch_size']}", flush=True)
    primary_call(initialize_output)
    best = float("inf")
    for epoch in range(config["epochs"]):
        train_ds.epoch = epoch
        train_loader = DataLoader(train_ds, batch_size=local_batch,
                                  sampler=distributed_indices(len(train_ds), config["seed"],
                                                              epoch, rank, world),
                                  num_workers=config["workers"], pin_memory=device.type == "cuda")
        model.train()
        running = 0.
        seen = 0
        with model.join() if distributed else nullcontext():
            for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['epochs']}",
                              disable=rank != 0):
                rgb = batch["rgb"].to(device, non_blocking=True)
                ids = batch["ids"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda" and config["amp"]):
                    prediction = model(rgb, ids, epoch >= config["edge_warmup_epochs"],
                                       config["edge_threshold"], config["min_region_area"])
                    loss = prediction["local_loss"] + config["relation_weight"] * prediction["relation_loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                running += loss.item() * len(rgb)
                seen += len(rgb)
        if distributed:
            totals = torch.tensor([running, seen], dtype=torch.float64, device=device)
            dist.all_reduce(totals)
            running, seen = totals.tolist()
        raw_model = model.module if distributed else model
        scores = validate(raw_model, val_loader, device, config)
        record = {"epoch": epoch + 1, "train_loss": running / len(train_ds),
                  "validation": scores}
        improved = epoch >= config["edge_warmup_epochs"] and scores["loss"] < best
        def save_epoch():
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            checkpoint = {"architecture": "exp_c_context_regions_v1", "epoch": epoch + 1,
                          "model": raw_model.state_dict(), "config": config,
                          "validation": scores, "world_size": world}
            torch.save(checkpoint, output / "latest.pt")
            if improved:
                torch.save(checkpoint, output / "best.pt")
            print(json.dumps(record), flush=True)
        primary_call(save_epoch)
        if improved:
            best = scores["loss"]
    if distributed:
        dist.destroy_process_group()


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config_exp_c.json")
    parser.add_argument("--output", type=Path, default=root / "runs/exp-c-addv4")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
