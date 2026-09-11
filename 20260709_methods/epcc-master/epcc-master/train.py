import os
import random
import warnings

import numpy as np
import torch
from torch import optim, utils
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import wandb
except ImportError:
    class _WandbStub:
        @staticmethod
        def init(*args, **kwargs):
            return None

        @staticmethod
        def log(*args, **kwargs):
            return None

        @staticmethod
        def finish():
            return None

    wandb = _WandbStub()

from args import *
from dataloaders import *
from models import *
from utils import *

warnings.filterwarnings("ignore")


def reproduce(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def build_train_transform(args):
    if not args.use_augmentation:
        return None
    return Compose([RandomCrop(size=0.7, ratio=0.8), RandomNoise(ratio=0.5, std=0.01)])


def build_datasets(args, dataloader, train_transform, val_transform):
    if args.dataset_format == "txt_split":
        train_dataset = dataloader(
            args.train_txt,
            rgb_dir=args.rgb_dir,
            wp_dir=args.wp_dir,
            transform=train_transform,
        )
        val_dataset = dataloader(
            args.val_txt,
            rgb_dir=args.rgb_dir,
            wp_dir=args.wp_dir,
            transform=val_transform,
        )
        return train_dataset, val_dataset

    train_dataset = dataloader(
        args.data_dir,
        mode="train",
        transform=train_transform,
        cross_validation=args.cross_validation,
        fold_num=args.fold_num,
        fold_index=args.fold_index,
        shuffle=args.shuffle,
        random_seed=args.random_seed,
    )
    val_dataset = dataloader(
        args.val_dir,
        mode="val",
        transform=val_transform,
        cross_validation=args.cross_validation,
        fold_num=args.fold_num,
        fold_index=args.fold_index,
        shuffle=args.shuffle,
        random_seed=args.random_seed,
    )
    return train_dataset, val_dataset


def wandb_enabled(args):
    return bool(args.use_wandb)


def create_summary_writer(args):
    if SummaryWriter is None:
        return None
    log_dir = os.path.join(args.tensorboard_dir, args.model_name)
    os.makedirs(log_dir, exist_ok=True)
    return SummaryWriter(log_dir=log_dir)


def wrap_model_for_multigpu(model, device):
    model = model.to(device)
    if device.type == "cuda":
        visible_device_count = torch.cuda.device_count()
        if visible_device_count > 1:
            model = torch.nn.DataParallel(model)
            model = model.to(device)
    return model


def build_optimizer(args, model):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    if args.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2
        )
    raise NotImplementedError(
        f"Optimizer {args.optimizer} is not support now, please choose from ['adam', 'adamw']"
    )


def build_scheduler(args, optimizer, total_epochs):
    warmup_epochs = max(0, min(args.warmup_epochs, total_epochs))
    schedulers = []
    milestones = []
    if warmup_epochs > 0:
        warmup = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0 / 20.0,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        schedulers.append(warmup)
        milestones.append(warmup_epochs)

    cosine_epochs = max(1, total_epochs - warmup_epochs)
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=args.lr * args.min_lr_ratio,
    )
    schedulers.append(cosine)
    if len(schedulers) == 1:
        return schedulers[0]
    return optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=schedulers, milestones=milestones
    )


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def model_inference(model, inputs):
    if isinstance(model, torch.nn.DataParallel):
        return model.module.inference(inputs)
    return model.inference(inputs)


def should_stop_early(validation_history, window_size, delta):
    if window_size <= 0:
        return False
    if len(validation_history) < window_size:
        return False
    window = validation_history[-window_size:]
    return max(window) - min(window) < delta


def save_training_checkpoint(model, save_path, epoch, best_ae):
    state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
    checkpoint = {
        "state_dict": {f"model.{k}": v.detach().cpu() for k, v in state_dict.items()},
        "epoch": epoch,
        "best_ae": float(best_ae),
    }
    torch.save(checkpoint, save_path)


def run_validation(model, val_loader, device):
    model.eval()
    aes = []
    with torch.no_grad():
        for batch in val_loader:
            batch = move_batch_to_device(batch, device)
            inputs = batch["input"]
            if "extra_input" in batch:
                inputs = {"input": inputs, "extra_input": batch["extra_input"]}
            illum = batch["illum"]
            out = model_inference(model, inputs)
            ae = angular_error_torch(out, illum)
            aes.append(ae.detach().cpu())
    return torch.stack(aes) if aes else torch.empty(0)


def main(args):
    torch.set_float32_matmul_precision("high")
    reproduce(args.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cls, dataloader, loss_function = load_model(args, args.model_name)
    model = wrap_model_for_multigpu(model_cls(), device)
    if args.resume:
        try:
            ckpt_path = args.ckpt or os.path.join(args.checkpoint_path, args.model_name, "best.ckpt")
            load_ckpt(model, ckpt_path)
            print("Resume from ckpt")
        except Exception:
            print("Can't find the ckpt file")

    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer, args.epochs)
    save_dir = os.path.join(args.checkpoint_path, args.model_name)
    os.makedirs(save_dir, exist_ok=True)

    train_transform = build_train_transform(args)
    val_transform = None
    train_dataset, valset = build_datasets(args, dataloader, train_transform, val_transform)

    persistent_workers = args.num_workers > 0
    train_loader = utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=persistent_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = utils.data.DataLoader(
        valset,
        batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        persistent_workers=persistent_workers,
        pin_memory=True,
        drop_last=False,
    )

    if wandb_enabled(args):
        wandb.init(
            project="awb",
            config={
                "learning_rate": args.lr,
                "architecture": args.model_name,
                "dataset": args.dataset_name,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "seed": args.random_seed,
            },
        )
    writer = create_summary_writer(args)

    best_ae = float("inf")
    best_epoch = 0
    validation_ae_history = []
    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            inputs = batch["input"]
            if "extra_input" in batch:
                inputs = {"input": inputs, "extra_input": batch["extra_input"]}
            targets = batch["target"]

            optimizer.zero_grad(set_to_none=True)
            out = model(inputs)
            loss = loss_function(out, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            epoch_losses.append(loss.detach().cpu())

        scheduler.step()
        val_aes = run_validation(model, val_loader, device)
        avg_ae = val_aes.mean() if len(val_aes) > 0 else torch.tensor(float("inf"))
        avg_ae_value = float(avg_ae)
        validation_ae_history.append(avg_ae_value)
        epoch_loss_mean = torch.stack(epoch_losses).mean() if epoch_losses else None
        current_lr = optimizer.param_groups[0]["lr"]

        if wandb_enabled(args):
            if epoch_loss_mean is not None:
                wandb.log({"Train_loss": epoch_loss_mean, "Val_ae": avg_ae, "epoch": epoch})
            else:
                wandb.log({"Val_ae": avg_ae, "epoch": epoch})

        if avg_ae < best_ae:
            best_ae = float(avg_ae)
            best_epoch = epoch
            torch.save(val_aes, os.path.join(save_dir, "best_ae_records.pth"))
            save_training_checkpoint(model, os.path.join(save_dir, "best.ckpt"), epoch, best_ae)

        if writer is not None:
            if epoch_loss_mean is not None:
                writer.add_scalar("train/loss", float(epoch_loss_mean), epoch)
            writer.add_scalar("train/lr", float(current_lr), epoch)
            writer.add_scalar("val/ae", avg_ae_value, epoch)
            writer.add_scalar("val/best_ae", float(best_ae), epoch)

        if bool(args.enable_early_stop) and should_stop_early(
            validation_ae_history,
            args.early_stop_window,
            args.early_stop_delta,
        ):
            current_window = validation_ae_history[-args.early_stop_window :]
            print(
                "Early stop triggered at epoch {}: validation mean angular error "
                "range over last {} epochs is {:.6f} < {:.6f}".format(
                    epoch,
                    args.early_stop_window,
                    max(current_window) - min(current_window),
                    args.early_stop_delta,
                )
            )
            break

    print(f"Best average angular error: {best_ae}, found at epoch: {best_epoch}")
    print(f"Model saved to: {save_dir}")

    if writer is not None:
        writer.close()
    if wandb_enabled(args):
        wandb.finish()


if __name__ == "__main__":
    args = parse_func()
    main(args)
