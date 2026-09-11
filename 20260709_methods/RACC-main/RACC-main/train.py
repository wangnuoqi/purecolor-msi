import os
import random
import warnings

try:
    import lightning as L
except ImportError:
    import pytorch_lightning as L
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
try:
    from lightning.pytorch.callbacks import ModelCheckpoint
except ImportError:
    from pytorch_lightning.callbacks import ModelCheckpoint
from torch import optim, utils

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
from models.model_factory import load_model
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
    transforms = []
    if args.use_augmentation:
        transforms.extend(
            [
                RandomCrop(size=0.7, ratio=0.8),
                RandomNoise(ratio=0.5, std=0.01),
            ]
        )
    transforms.append(Resize((args.input_size, args.input_size)))
    return Compose(transforms)


def build_datasets(args, dataloader, train_transform, val_transform):
    use_native_c5 = getattr(args, "model_basename", "") == "c5_native"
    train_transform_arg = None if use_native_c5 else train_transform
    val_transform_arg = None if use_native_c5 else val_transform
    if args.dataset_format == "txt_split":
        train_dataset = dataloader(
            args.train_txt,
            rgb_dir=args.rgb_dir,
            wp_dir=args.wp_dir,
            transform=train_transform_arg,
        )
        val_dataset = dataloader(
            args.val_txt,
            rgb_dir=args.rgb_dir,
            wp_dir=args.wp_dir,
            transform=val_transform_arg,
        )
        return maybe_wrap_c5_cached_datasets(args, train_dataset, val_dataset)

    train_dataset = dataloader(
        args.data_dir,
        mode="train",
        transform=train_transform_arg,
        cross_validation=args.cross_validation,
        fold_num=args.fold_num,
        fold_index=args.fold_index,
        shuffle=args.shuffle,
        random_seed=args.random_seed,
    )
    val_dataset = dataloader(
        args.val_dir,
        mode="val",
        transform=val_transform_arg,
        cross_validation=args.cross_validation,
        fold_num=args.fold_num,
        fold_index=args.fold_index,
        shuffle=args.shuffle,
        random_seed=args.random_seed,
    )
    return maybe_wrap_c5_cached_datasets(args, train_dataset, val_dataset)


def wandb_enabled(args):
    return bool(args.use_wandb)


def should_use_manual_dataparallel(args, accelerator):
    return accelerator == "gpu" and os.name == "nt" and args.devices > 1


def build_trainer_strategy(args, accelerator):
    if should_use_manual_dataparallel(args, accelerator):
        return "auto"
    return args.strategy


def build_trainer_devices(args, accelerator):
    if accelerator != "gpu":
        return 1
    if should_use_manual_dataparallel(args, accelerator):
        return 1
    return args.devices


def build_tensorboard_log_dir(model_name, project_root=None):
    if project_root is None:
        project_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(project_root, "tensorboard_logs", model_name)


def close_tensorboard_writer(writer):
    if writer is not None:
        writer.close()


def should_stop_early(validation_history, window_size, delta):
    if window_size <= 0:
        return False
    if len(validation_history) < window_size:
        return False
    window = validation_history[-window_size:]
    return max(window) - min(window) < delta


class LightningTrainer(L.LightningModule):

    def __init__(self, model, loss, args, data_transform=None, save_dir=None):
        super().__init__()
        self.model = model()
        if should_use_manual_dataparallel(args, "gpu") and torch.cuda.is_available():
            visible_device_count = torch.cuda.device_count()
            device_count = min(args.devices, visible_device_count)
            if device_count > 1:
                self.model = torch.nn.DataParallel(
                    self.model, device_ids=list(range(device_count))
                )
        if args.resume:
            try:
                if args.ckpt is not None:
                    load_ckpt(self.model, args.ckpt)
                else:
                    load_ckpt(self.model, os.path.join(save_dir, "best.ckpt"))
                print("Resume from ckpt")
            except:
                print("Can't find the ckpt file")
        self.loss_func = loss
        self.data_transform = data_transform
        self.best_ae = float("inf")
        self.validation_aes = []
        self.save_dir = save_dir
        self.best_ae_records = []
        self.best_epoch = 0
        self.args = args
        self.validation_ae_history = []
        self.tb_writer = SummaryWriter(
            log_dir=build_tensorboard_log_dir(args.model_name)
        )

    def _model_for_inference(self):
        if isinstance(self.model, torch.nn.DataParallel):
            return self.model.module
        return self.model

    def training_step(self, batch, batch_idx):
        self.model.train()
        if self.data_transform is not None:
            batch = self.data_transform(batch)
        inputs = batch["input"]
        if "extra_input" in batch:
            extra_inputs = batch["extra_input"]
            inputs = {"input": inputs, "extra_input": extra_inputs}
        targets = batch["target"]

        out = self.model(inputs)
        loss = self.loss_func(out, targets)

        if wandb_enabled(self.args):
            wandb.log({"Train_loss": loss})
        self.tb_writer.add_scalar(
            "train/loss", loss.detach().item(), self.global_step
        )

        return loss

    def on_train_epoch_end(self):
        self.lr_schedulers().step()

    def validation_step(self, batch, batch_idx):
        self.model.eval()
        inputs = batch["input"]
        illum = batch["illum"]

        if "extra_input" in batch:
            extra_inputs = batch["extra_input"]
            inputs = {"input": inputs, "extra_input": extra_inputs}

        with torch.no_grad():
            out = self._model_for_inference().inference(inputs)
        try:
            ae = angular_error_torch(out, illum)
        except:
            print(out)
            exit(0)
        self.validation_aes.append(ae)

        return ae

    def on_validation_epoch_end(self):
        aes = torch.stack(self.validation_aes)
        avg_ae = aes.mean()
        avg_ae_value = avg_ae.detach().item()
        self.validation_ae_history.append(avg_ae_value)

        if wandb_enabled(self.args):
            wandb.log({"Val_ae": avg_ae})
        self.tb_writer.add_scalar(
            "val/mean_ae", avg_ae_value, self.current_epoch
        )

        if avg_ae < self.best_ae and self.current_epoch > 3:
            self.best_ae = avg_ae
            self.best_epoch = self.current_epoch
            torch.save(aes, os.path.join(self.save_dir, "best_ae_records.pth"))
            self.trainer.save_checkpoint(os.path.join(self.save_dir, "best.ckpt"))

        if bool(self.args.enable_early_stop) and should_stop_early(
            self.validation_ae_history,
            self.args.early_stop_window,
            self.args.early_stop_delta,
        ):
            print(
                "Early stop triggered at epoch {}: validation mean angular error "
                "range over last {} epochs is {:.6f} < {:.6f}".format(
                    self.current_epoch,
                    self.args.early_stop_window,
                    max(self.validation_ae_history[-self.args.early_stop_window :])
                    - min(self.validation_ae_history[-self.args.early_stop_window :]),
                    self.args.early_stop_delta,
                )
            )
            self.trainer.should_stop = True
        self.validation_aes = []

    def on_fit_end(self):
        close_tensorboard_writer(self.tb_writer)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        inputs = batch["input"]
        y_hat = self.model(inputs)
        return y_hat

    def configure_optimizers(self):
        if self.args.optimizer == "adam":
            optimizer_class = torch.optim.Adam
            optimizer_args = {"lr": self.args.lr, "betas": (0.9, 0.999)}
        elif self.args.optimizer == "adamw":
            optimizer_class = torch.optim.AdamW
            optimizer_args = {
                "lr": self.args.lr,
                "betas": (0.9, 0.999),
                "weight_decay": 1e-2,
            }
        else:
            raise (
                NotImplementedError(
                    "Optimizer {} is not support now, please choose from {}".format(
                        self.args.optimizer, ["adam", "adamw"]
                    )
                )
            )

        model_params = self.parameters()

        self.optimizer = optimizer_class(model_params, **optimizer_args)
        warmup_epochs = max(0, min(self.args.warmup_epochs, self.trainer.max_epochs))
        schedulers = []
        milestones = []
        if warmup_epochs > 0:
            warmup = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0 / 20.0,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            schedulers.append(warmup)
            milestones.append(warmup_epochs)

        cosine_epochs = max(1, self.trainer.max_epochs - warmup_epochs)
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=cosine_epochs,
            eta_min=self.args.lr * self.args.min_lr_ratio,
        )
        schedulers.append(cosine)
        if len(schedulers) == 1:
            self.scheduler = schedulers[0]
        else:
            self.scheduler = optim.lr_scheduler.SequentialLR(
                self.optimizer, schedulers=schedulers, milestones=milestones
            )
        return [self.optimizer], [self.scheduler]


def main(args):
    torch.set_float32_matmul_precision("high")
    model_name = args.model_name
    epochs = args.epochs
    batch_size = args.batch_size
    lr = args.lr
    reproduce(args.random_seed)

    model, dataloader, loss_function = load_model(args, model_name)
    save_dir = os.path.join(args.checkpoint_path, model_name)
    os.makedirs(save_dir, exist_ok=True)
    traniner = LightningTrainer(
        model=model, args=args, loss=loss_function, save_dir=save_dir
    )

    train_transform = build_train_transform(args)

    val_transform = Compose([Resize((args.input_size, args.input_size))])

    train_dataset, valset = build_datasets(
        args, dataloader, train_transform, val_transform
    )
    train_loader = utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=True,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = utils.data.DataLoader(
        valset,
        batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        persistent_workers=True,
        pin_memory=True,
        drop_last=False,
    )

    if args.save_iter > 0:
        checkpoint_callback = ModelCheckpoint(
            dirpath=save_dir,
            filename="{epoch:02d}",
            every_n_epochs=args.save_iter,
            save_top_k=-1,
        )
    else:
        checkpoint_callback = None
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    strategy = build_trainer_strategy(args, accelerator)
    trainer_devices = build_trainer_devices(args, accelerator)
    trainer = L.Trainer(
        max_epochs=epochs,
        precision="32",
        accelerator=accelerator,
        devices=trainer_devices,
        strategy=strategy,
        enable_checkpointing=True,
        gradient_clip_val=0.1,
        callbacks=checkpoint_callback,
    )

    if wandb_enabled(args):
        wandb.init(
            project="awb",
            config={
                "learning_rate": lr,
                "architecture": model_name,
                "dataset": "PolyuAWB",
                "batch_size": batch_size,
                "epochs": epochs,
            },
        )

    trainer.fit(
        model=traniner, train_dataloaders=train_loader, val_dataloaders=val_loader
    )
    print(
        "Best average angular error: {}, found at epoch: {}".format(
            traniner.best_ae, traniner.best_epoch
        )
    )
    print("Model saved to: {}".format(save_dir))

    if wandb_enabled(args):
        wandb.finish()


if __name__ == "__main__":
    args = parse_func()
    main(args)
