"""DDP training for full-image Exp-E UV relations."""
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

from model import ARCHITECTURE, MultiScaleUVRelation

V4 = Path(__file__).resolve().parents[2] / "v4"
sys.path.insert(0, str(V4))
from maskpred.data import distributed_indices
from maskpred.distributed import init_nccl, primary_call


class SceneDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], augment: bool, seed: int):
        self.root, self.rows, self.augment, self.seed, self.epoch = root, rows, augment, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image_norm_srgb"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.root / row["instance_ids"]) as image:
            ids = np.asarray(image, dtype=np.int64).copy()
        if rgb.shape[:2] != ids.shape:
            raise ValueError(f"Image/ID mismatch: {row['sample']}")
        if self.augment:
            digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{row['sample']}".encode()).digest()
            if digest[0] & 1:
                rgb, ids = rgb[:, ::-1], ids[:, ::-1]
            if digest[1] & 1:
                rgb, ids = rgb[::-1], ids[::-1]
        return {"rgb": torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255,
                "ids": torch.from_numpy(ids.copy()).long()}


def read_split(manifest: Path, fraction: float, seed: int):
    train, val = [], []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"sample", "source_sample", "image_norm_srgb", "instance_ids", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {sorted(required)}")
        for row in reader:
            if row["split"] != "train":
                continue
            slim = {key: row[key] for key in required if key != "split"}
            digest = hashlib.sha256(f"{seed}:{row['source_sample']}".encode()).digest()
            value = int.from_bytes(digest[:8], "big") / 2**64
            (val if value < fraction else train).append(slim)
    if not train or not val:
        raise ValueError("Train and validation splits must both be nonempty")
    return train, val


@torch.no_grad()
def validate(model, loader, device, pairs_per_class):
    model.eval()
    total = count = 0.
    for batch in loader:
        rgb, ids = batch["rgb"].to(device), batch["ids"].to(device)
        loss = model(rgb, ids, pairs_per_class)["loss"]
        total += float(loss) * len(rgb)
        count += len(rgb)
    if dist.is_initialized():
        totals = torch.tensor([total, count], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        total, count = totals.tolist()
    return total / count


def run(args):
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = (config_path.parent / config["train_manifest"]).resolve()
    train_rows, val_rows = read_split(manifest, config["holdout_fraction"], config["seed"])
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    device = init_nccl() if distributed else torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    if config["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by WORLD_SIZE")
    local_batch = config["batch_size"] // world
    train_ds = SceneDataset(manifest.parent, train_rows, True, config["seed"])
    val_ds = SceneDataset(manifest.parent, val_rows, False, config["seed"])
    val_loader = DataLoader(val_ds, batch_size=local_batch,
        sampler=distributed_indices(len(val_ds), 0, 0, rank, world, False),
        num_workers=config["workers"], pin_memory=device.type == "cuda")
    model = MultiScaleUVRelation(config["embedding_dim"], config["branch_width"],
                                 config["pair_hidden"]).to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["amp"])
    output = args.output.resolve()

    def initialize_output():
        if output.exists():
            raise FileExistsError(f"Output exists: {output}")
        output.mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (output / "split.json").write_text(json.dumps({
            "train_samples": [row["sample"] for row in train_rows],
            "validation_samples": [row["sample"] for row in val_rows],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}, indent=2) + "\n")
        print(f"Train {len(train_rows)} / validation {len(val_rows)}, world={world}, "
              f"global batch={config['batch_size']}, sampled pairs/class="
              f"{config['pairs_per_class']}", flush=True)
    primary_call(initialize_output)
    best = float("inf")
    for epoch in range(config["epochs"]):
        train_ds.epoch = epoch
        loader = DataLoader(train_ds, batch_size=local_batch,
            sampler=distributed_indices(len(train_ds), config["seed"], epoch, rank, world),
            num_workers=config["workers"], pin_memory=device.type == "cuda")
        model.train(); total = seen = 0.
        with model.join() if distributed else nullcontext():
            for batch in tqdm(loader, desc=f"Epoch {epoch + 1}/{config['epochs']}", disable=rank != 0):
                rgb, ids = batch["rgb"].to(device), batch["ids"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,
                                    enabled=device.type == "cuda" and config["amp"]):
                    loss = model(rgb, ids, config["pairs_per_class"])["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer); scaler.update()
                total += float(loss.detach()) * len(rgb); seen += len(rgb)
        if distributed:
            sums = torch.tensor([total, seen], dtype=torch.float64, device=device)
            dist.all_reduce(sums); total, seen = sums.tolist()
        raw_model = model.module if distributed else model
        val_loss = validate(raw_model, val_loader, device, config["pairs_per_class"])
        record = {"epoch": epoch + 1, "train_loss": total / seen, "validation_loss": val_loss}
        improved = val_loss < best

        def save_epoch():
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            checkpoint = {"architecture": ARCHITECTURE, "epoch": epoch + 1,
                          "model": raw_model.state_dict(), "config": config,
                          "validation_loss": val_loss, "world_size": world}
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
    parser.add_argument("--config", type=Path, default=root / "config_exp_e.json")
    parser.add_argument("--output", type=Path, default=root / "runs/exp-e-multiscale-uv")
    parser.add_argument("--device")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
