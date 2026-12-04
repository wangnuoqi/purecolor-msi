"""Train V5 Exp-B with one sampled UV reference per instance ID."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from uv_residual import (ARCHITECTURE, UVResidualMLP, select_candidate_region,
                         pixel_uv, uv_instance_relation_loss, relation_counts, sample_instance_references)
from tqdm.auto import tqdm


def load_v4(checkpoint, device):
    v4_dir = Path(__file__).resolve().parents[2] / "v4"
    sys.path.insert(0, str(v4_dir))
    from maskpred.engine import load_checkpoint
    model, cfg, ck, _ = load_checkpoint(checkpoint, device)
    if ck.get("variant") != "rgb":
        raise ValueError("Exp-B requires the V4 Exp-D RGB checkpoint")
    return model, cfg, ck


def build_dataset(csv_path, split, image_column, require_ids, augment=False, seed=0,
                  validate_files=True):
    from maskpred.data import PairDataset
    csv_path = Path(csv_path).resolve()
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if require_ids and (not rows or any(not row.get("instance_ids") for row in rows if row.get("split") == split)):
        raise ValueError(f"{csv_path} must provide instance_ids for every {split} row")
    if require_ids and validate_files:
        from PIL import Image
        for row in rows:
            if row.get("split") != split:
                continue
            ids_path = csv_path.parent / row["instance_ids"]
            if not ids_path.is_file():
                raise FileNotFoundError(ids_path)
            with Image.open(ids_path) as im:
                if im.mode not in ("L", "P", "I", "I;16"):
                    raise ValueError(f"instance_ids must be a single-channel ID image: {ids_path}")
    ds = PairDataset(csv_path, split, seed=seed, augment=augment,
                     image_column=image_column, check_files=validate_files)
    if require_ids and any("instance_ids" not in row or not row["instance_ids"] for row in ds.rows):
        raise ValueError("Every training image must have a pixelwise instance_ids label")
    return ds


def pixel_metrics(pred, target, valid):
    pred = pred.bool() & valid.bool()
    target = target.bool() & valid.bool()
    tp = (pred & target).sum().item()
    fp = (pred & ~target & valid.bool()).sum().item()
    fn = (~pred & target & valid.bool()).sum().item()
    union = tp + fp + fn
    return {"iou": tp / union if union else 1.0,
            "precision": tp / (tp + fp) if tp + fp else 1.0,
            "recall": tp / (tp + fn) if tp + fn else 1.0,
            "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def evaluate(d_model, uv_model, loader, device, color_space, threshold, similarity_threshold, amp, max_groups=64):
    uv_model.eval()
    sums = {name: 0.0 for name in ("tp", "fp", "fn", "d_tp", "d_fp", "d_fn", "candidate", "kept", "reject_positive", "reject_negative", "group_budget_exhausted")}
    for batch in tqdm(loader, desc="Mask validation", disable=dist.is_initialized() and dist.get_rank() != 0):
        rgb = batch["rgb"].to(device)
        target = batch["target"].to(device) > 0
        valid = valid_pixels(rgb, color_space)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            d_out = d_model(rgb)
        d_prob = d_out["max_probability"].float()
        # Match V4 validity before grouping, so excluded pixels cannot join regions.
        selection = select_candidate_region(uv_model, pixel_uv(rgb, color_space),
            d_prob.masked_fill(~valid, 0), threshold, similarity_threshold, max_groups)
        candidate = selection["candidate_mask"]
        kept = selection["final_mask"]
        for prefix, pred in (("d_", candidate), ("", kept)):
            m = pixel_metrics(pred, target, valid)
            for key in ("tp", "fp", "fn"):
                sums[prefix + key] += m[key]
        sums["group_budget_exhausted"] += sum(selection["group_budget_exhausted"])
        sums["candidate"] += candidate.sum().item()
        sums["kept"] += kept.sum().item()
        sums["reject_positive"] += (candidate & target & ~kept).sum().item()
        sums["reject_negative"] += (candidate & ~target & ~kept).sum().item()
    if dist.is_initialized():
        totals = torch.tensor(list(sums.values()), dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        sums = dict(zip(sums, totals.tolist()))
    def metrics(tp, fp, fn):
        return {"iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
                "precision": tp / (tp + fp) if tp + fp else 1.0,
                "recall": tp / (tp + fn) if tp + fn else 1.0}
    return {"d_only": metrics(sums["d_tp"], sums["d_fp"], sums["d_fn"]),
            "d_plus_uv": metrics(sums["tp"], sums["fp"], sums["fn"]),
            "candidate_pixels": sums["candidate"], "kept_pixels": sums["kept"],
            "candidate_positive_rejected": sums["reject_positive"],
            "candidate_negative_rejected": sums["reject_negative"],
            "group_budget_exhausted_images": sums["group_budget_exhausted"]}


@torch.no_grad()
def evaluate_relations(model, loader, device, color_space, feature_fn=pixel_uv):
    model.eval()
    counts = torch.zeros(4, dtype=torch.float64, device=device)
    loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
    for batch in tqdm(loader, desc="Color relation validation", disable=dist.is_initialized() and dist.get_rank() != 0):
        rgb, ids = batch["rgb"].to(device), batch["instance_ids"].to(device)
        reference_indices, reference_valid = sample_instance_references(ids)
        output = model(feature_fn(rgb, color_space), reference_indices, reference_valid)
        valid = torch.ones_like(ids[:, None], dtype=torch.bool)
        loss = uv_instance_relation_loss(output["relation_logits"], output["reference_indices"], ids, valid, output["reference_valid"])
        counts += relation_counts(output["relation_logits"], output["reference_indices"], ids,
                                  output["reference_valid"])
        loss_sum += torch.tensor([float(loss)*len(rgb), len(rgb)], device=device)
    if dist.is_initialized():
        dist.all_reduce(counts); dist.all_reduce(loss_sum)
    same, different, same_pass, different_pass = counts.tolist()
    positive = same_pass/same if same else None
    negative = 1-different_pass/different if different else None
    return {"loss": float(loss_sum[0]/loss_sum[1].clamp_min(1)),
            "same_pair_recall": positive, "different_pair_recall": negative,
            "different_pair_false_pass_rate": different_pass/different if different else None,
            "balanced_accuracy": (positive+negative)/2 if positive is not None and negative is not None else None,
            "same_pairs": same, "different_pairs": different}


def valid_pixels(rgb, color_space):
    from maskpred.features import valid_pixels as v4_valid_pixels
    return v4_valid_pixels(rgb, color_space)


def restore_checkpoint(checkpoint_path, model, optimizer, scaler, config,
                       expected_architecture, expected_experiment, world_size,
                       global_batch_size, device):
    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    if checkpoint.get("architecture") != expected_architecture:
        raise ValueError("Resume checkpoint architecture does not match")
    if checkpoint.get("experiment") != expected_experiment:
        raise ValueError("Resume checkpoint experiment does not match")
    if checkpoint.get("world_size") != world_size:
        raise ValueError("Resume checkpoint world_size does not match")
    if checkpoint.get("global_batch_size") != global_batch_size:
        raise ValueError("Resume checkpoint global batch_size does not match")
    saved_config = checkpoint.get("config", {})
    for key in set(saved_config) | set(config):
        if key == "workers":
            continue
        if saved_config.get(key) != config.get(key):
            raise ValueError(f"Resume checkpoint config mismatch for {key}")
    model.load_state_dict(checkpoint["uv_model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint.get("scaler", {}))
    return checkpoint


def run(args, model_class=UVResidualMLP, expected_architecture=ARCHITECTURE,
        feature_fn=pixel_uv, validate_dataset_files=True):
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text())
    if cfg.get("architecture") != expected_architecture:
        raise ValueError("Use config_exp_b.json for the revised relation-only trainer")
    if cfg.get("sampling") != "one_pixel_per_instance_id":
        raise ValueError("Exp-B requires sampling=one_pixel_per_instance_id")
    relations_only = cfg.get("validation_mode") == "relations_only"
    base = config_path.parent
    resolve = lambda p: str((base / p).resolve()) if not Path(p).is_absolute() else p
    d_path = resolve(cfg["d_checkpoint"]) if not relations_only else None
    train_csv = resolve(cfg["train_csv"])
    val_csv = resolve(cfg["validation_csv"]) if not relations_only else None
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v4"))
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        from maskpred.distributed import init_nccl
        device = init_nccl()
    else:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    if cfg["batch_size"] % world:
        raise ValueError("Global batch_size must be divisible by world size")
    random.seed(cfg.get("seed", 20261117)); np.random.seed(cfg.get("seed", 20261117)); torch.manual_seed(cfg.get("seed", 20261117))
    d_model = d_ck = None
    if not relations_only:
        d_model, d_cfg, d_ck = load_v4(d_path, device)
        if d_cfg.input_color_space != cfg["input_color_space"] or d_cfg.image_column != cfg["image_column"]:
            raise ValueError("Exp-B input color space/image column must match frozen D")
        for p in d_model.parameters():
            p.requires_grad_(False)
        d_model.eval()
    train_ds = build_dataset(train_csv, "train", cfg["image_column"], True,
        True, cfg.get("seed", 20261117), validate_dataset_files)
    val_ds = (None if relations_only else build_dataset(
        val_csv, "val", cfg["image_column"], False, False,
        cfg.get("seed", 20261117), validate_dataset_files))
    # Disjoint image-level holdout measures relations without leaking training pairs.
    relation_ds = build_dataset(train_csv, "train", cfg["image_column"], False,
        False, cfg.get("seed", 20261117), validate_dataset_files)
    fraction = cfg.get("relation_validation_fraction", .05)
    if not 0 < fraction < 1 or len(train_ds) < 2:
        raise ValueError("Relation holdout requires >=2 samples and fraction in (0,1)")
    if cfg.get("relation_validation_split") == "source_hash":
        if any(not row.get("source_sample") for row in train_ds.rows):
            raise ValueError("source_hash split requires source_sample for every training row")
        split_seed = cfg.get("split_seed", cfg.get("seed", 20261117))
        held, training = [], []
        for row in train_ds.rows:
            digest = hashlib.sha256(f"{split_seed}:{row['source_sample']}".encode()).digest()
            value = int.from_bytes(digest[:8], "big") / 2**64
            (held if value < fraction else training).append(row)
        if not held or not training:
            raise ValueError("source_hash split produced an empty training or validation set")
        relation_ds.rows, train_ds.rows = held, training
    elif cfg.get("relation_validation_split", "sample_rank") == "sample_rank":
        ordered = sorted(train_ds.rows, key=lambda r: hashlib.sha256(
            f"{cfg.get('seed', 20261117)}:{r['sample']}".encode()).hexdigest())
        held_count = min(len(ordered)-1, max(1, round(len(ordered)*fraction)))
        relation_ds.rows = ordered[:held_count]
        train_ds.rows = ordered[held_count:]
    else:
        raise ValueError("Unknown relation_validation_split")
    from maskpred.data import distributed_indices
    relation_loader = DataLoader(relation_ds, batch_size=cfg["batch_size"] // world,
        sampler=distributed_indices(len(relation_ds), 0, 0, rank, world, shuffle=False),
        num_workers=cfg.get("workers", 0))
    val_loader = None
    if val_ds is not None:
        val_indices = distributed_indices(len(val_ds), 0, 0, rank, world, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"] // world, sampler=val_indices,
                                num_workers=cfg.get("workers", 0), pin_memory=device.type == "cuda")
    uv_model = model_class(cfg["embedding_dim"], cfg["hidden"]).to(device)
    if distributed:
        uv_model = DistributedDataParallel(uv_model, device_ids=[device.index])
    optimizer = torch.optim.AdamW(uv_model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True) and device.type == "cuda")
    out_dir = (Path(args.output).resolve() if args.output else
               Path(resolve(cfg.get("output_dir", "runs/exp-b-addv3-id-sampled"))))
    resume = bool(getattr(args, "resume", False))
    resume_checkpoint = None
    start_epoch = 0
    if resume:
        resume_path = out_dir / "latest.pt"
        if not resume_path.is_file():
            raise FileNotFoundError(f"No latest checkpoint to resume: {resume_path}")
        resume_checkpoint = restore_checkpoint(
            resume_path, uv_model.module if distributed else uv_model,
            optimizer, scaler, cfg, expected_architecture,
            cfg.get("experiment", "exp-b"), world, cfg["batch_size"], device)
        start_epoch = int(resume_checkpoint["epoch"])
        if not 0 < start_epoch < cfg["epochs"]:
            raise ValueError(f"Checkpoint epoch {start_epoch} is not before configured "
                             f"final epoch {cfg['epochs']}")
    from maskpred.distributed import primary_call
    def initialize_output():
        out_dir.mkdir(parents=True, exist_ok=True)
        if resume:
            required = (out_dir / "latest.pt", out_dir / "history.jsonl",
                        out_dir / "data_split.json")
            if not all(path.is_file() for path in required):
                raise FileNotFoundError(f"Incomplete run directory for resume: {out_dir}")
        elif (out_dir / "latest.pt").exists() or (out_dir / "history.jsonl").exists():
            raise FileExistsError(f"Output already contains training results: {out_dir}; choose a new --output or pass --resume")
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        provenance = {"train_samples": [r["sample"] for r in train_ds.rows],
            "relation_validation_samples": [r["sample"] for r in relation_ds.rows],
            "train_manifest_sha256": hashlib.sha256(Path(train_csv).read_bytes()).hexdigest()}
        if val_csv is not None:
            provenance["mask_validation_manifest_sha256"] = hashlib.sha256(Path(val_csv).read_bytes()).hexdigest()
        split_path = out_dir / "data_split.json"
        if resume:
            if json.loads(split_path.read_text()) != provenance:
                raise ValueError("Resume data split or manifest differs from the existing run")
        else:
            split_path.write_text(json.dumps(provenance, indent=2) + "\n")
        print(f"Relation training: {len(train_ds)} images; heldout: {len(relation_ds)}; "
              f"global batch={cfg['batch_size']}" +
              (f"; frozen D mask validation: {len(val_ds)}" if val_ds is not None else ""), flush=True)
        if resume:
            print(f"Resuming from epoch {start_epoch}/{cfg['epochs']}: "
                  f"{out_dir / 'latest.pt'}", flush=True)
    primary_call(initialize_output)
    d_hash = (primary_call(lambda: hashlib.sha256(Path(d_path).read_bytes()).hexdigest())
              if d_path is not None else None)
    history_path = out_dir / "history.jsonl"
    best_iou, best_relation_accuracy = -1., -1.
    if resume:
        for line in history_path.read_text().splitlines():
            if not line.strip():
                continue
            prior = json.loads(line)
            if prior.get("validation") is not None:
                best_iou = max(best_iou, prior["validation"]["d_plus_uv"]["iou"])
            accuracy = (prior.get("relation_validation") or {}).get("balanced_accuracy")
            if accuracy is not None:
                best_relation_accuracy = max(best_relation_accuracy, accuracy)
    for epoch in range(start_epoch, cfg["epochs"]):
        train_ds.set_epoch(epoch)
        train_indices = distributed_indices(len(train_ds), cfg.get("seed", 20261117), epoch, rank, world)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"] // world, sampler=train_indices,
                                  num_workers=cfg.get("workers", 0), pin_memory=device.type == "cuda")
        uv_model.train(); loss_total = 0.; batches = 0
        with uv_model.join() if distributed else nullcontext():
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']} relation train", disable=rank != 0):
                rgb = batch["rgb"].to(device, non_blocking=True)
                ids = batch["instance_ids"].to(device, non_blocking=True)
                relation_valid = torch.ones_like(ids[:, None], dtype=torch.bool)
                optimizer.zero_grad(set_to_none=True)
                # No D prediction or GT mask enters the color relation forward/loss.
                with torch.autocast(device_type=device.type, enabled=cfg.get("amp", True) and device.type == "cuda"):
                    reference_indices, reference_valid = sample_instance_references(ids)
                    output = uv_model(feature_fn(rgb, cfg["input_color_space"]), reference_indices, reference_valid)
                    loss = uv_instance_relation_loss(output["relation_logits"], output["reference_indices"], ids, relation_valid, output["reference_valid"])
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(uv_model.parameters(), cfg.get("grad_clip", 1.0))
                scaler.step(optimizer); scaler.update()
                loss_total += float(loss.detach()) * len(rgb); batches += len(rgb)
        raw_uv_model = uv_model.module if distributed else uv_model
        if distributed:
            totals = torch.tensor([loss_total, batches], dtype=torch.float64, device=device)
            dist.all_reduce(totals)
            loss_total, batches = totals.tolist()
        val = None if relations_only else evaluate(d_model, raw_uv_model, val_loader, device, cfg["input_color_space"], cfg["threshold"], cfg["similarity_threshold"], cfg.get("amp", True), cfg["max_groups"])
        relation_val = evaluate_relations(raw_uv_model, relation_loader, device,
                                          cfg["input_color_space"], feature_fn)
        record = {"relation_validation": relation_val, "epoch": epoch + 1, "train_loss": loss_total / max(1, batches), "validation": val, "timestamp": time.time()}
        def save_epoch():
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            checkpoint = {"architecture": expected_architecture, "experiment": cfg.get("experiment", "exp-b"), "reference_sampling": "one_pixel_per_instance_id", "epoch": epoch + 1, "uv_model": raw_uv_model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scaler": scaler.state_dict(), "config": cfg,
                          "world_size": world, "global_batch_size": cfg["batch_size"],
                          "validation": val, "relation_validation": relation_val}
            if d_path is not None:
                checkpoint.update(d_checkpoint=d_path, d_checkpoint_sha256=d_hash,
                                  d_architecture_revision=d_ck.get("architecture_revision"))
            def save_checkpoint(name):
                temporary = out_dir / (name + ".tmp")
                torch.save(checkpoint, temporary)
                temporary.replace(out_dir / name)
            save_checkpoint("latest.pt")
            if val is not None and val["d_plus_uv"]["iou"] > best_iou:
                save_checkpoint("best.pt")
            accuracy = relation_val["balanced_accuracy"]
            if accuracy is not None and accuracy > best_relation_accuracy:
                save_checkpoint("best_relation.pt")
                if relations_only:
                    save_checkpoint("best.pt")
            print(json.dumps(record, ensure_ascii=False), flush=True)
        primary_call(save_epoch)
        if val is not None:
            best_iou = max(best_iou, val["d_plus_uv"]["iou"])
        if relation_val["balanced_accuracy"] is not None:
            best_relation_accuracy = max(best_relation_accuracy, relation_val["balanced_accuracy"])
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config_exp_b.json")))
    parser.add_argument("--output")
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true",
                        help="resume from latest.pt in the output directory")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
