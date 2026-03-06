import logging
import os
from datetime import datetime

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from DDPM_joint import DDPM
from Data_Preparation.data_for_eegdnet import prepare_data
from denoising_model_eegdnet_class import DualBranchDenoisingModel
from denoising_model_eegdnet_class_noise import DualBranchDenoisingModel_noise


def parse_artifact_types(raw_text):
    return tuple([x.strip().upper() for x in raw_text.split(",") if x.strip()])


def _setup_logger(log_dir, branch_name):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"d4pm-{branch_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_name = os.path.join(log_dir, f"train_{branch_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    file_handler = logging.FileHandler(file_name, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, file_name


class EpochMetricsFileLogger(Callback):
    def __init__(self, logger):
        super().__init__()
        self.file_logger = logger

    @staticmethod
    def _metric_to_float(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.detach().cpu().item())
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _log_epoch_metrics(self, trainer, stage_name):
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch + 1

        train_loss = self._metric_to_float(metrics.get("train_loss"))
        val_loss = self._metric_to_float(metrics.get("val_loss"))

        optimizer = trainer.optimizers[0] if trainer.optimizers else None
        learning_rate = None
        if optimizer is not None and optimizer.param_groups:
            learning_rate = float(optimizer.param_groups[0].get("lr", 0.0))

        parts = [f"Epoch {epoch}", f"stage={stage_name}"]
        if train_loss is not None:
            parts.append(f"train_loss={train_loss:.6f}")
        if val_loss is not None:
            parts.append(f"val_loss={val_loss:.6f}")
        if learning_rate is not None:
            parts.append(f"lr={learning_rate:.8g}")

        self.file_logger.info(" | ".join(parts))

    def on_train_epoch_end(self, trainer, pl_module):
        self._log_epoch_metrics(trainer, stage_name="train")

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self._log_epoch_metrics(trainer, stage_name="val")


class D4PMDataModule(pl.LightningDataModule):
    def __init__(
        self,
        config,
        n_type,
        artifact_types,
        combin_num,
        train_per,
        seed,
        num_workers,
        max_samples_per_artifact,
        branch,
    ):
        super().__init__()
        self.config = config
        self.n_type = n_type
        self.artifact_types = artifact_types
        self.combin_num = combin_num
        self.train_per = train_per
        self.seed = seed
        self.num_workers = num_workers
        self.max_samples_per_artifact = max_samples_per_artifact
        self.branch = branch

    def setup(self, stage=None):
        (
            X_train,
            y_train,
            y_train_noise,
            label_train,
            X_val,
            y_val,
            y_val_noise,
            label_val,
        ) = prepare_data(
            combin_num=self.combin_num,
            train_per=self.train_per,
            noise_type=self.n_type,
            artifact_types=self.artifact_types,
            seed=self.seed,
            max_samples_per_artifact=self.max_samples_per_artifact,
        )

        if self.branch == "eeg":
            target_train = y_train
            target_val = y_val
        else:
            target_train = y_train_noise
            target_val = y_val_noise

        X_train = torch.FloatTensor(X_train)
        target_train = torch.FloatTensor(target_train)
        label_train = torch.FloatTensor(label_train)
        X_val = torch.FloatTensor(X_val)
        target_val = torch.FloatTensor(target_val)
        label_val = torch.FloatTensor(label_val)

        self.train_set = TensorDataset(target_train, X_train, label_train)
        self.val_set = TensorDataset(target_val, X_val, label_val)

    def train_dataloader(self):
        batch_size = self.config["train"]["batch_size"]
        drop_last = len(self.train_set) >= batch_size
        return DataLoader(
            self.train_set,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        batch_size = self.config["train"]["batch_size"]
        drop_last = len(self.val_set) >= batch_size
        return DataLoader(
            self.val_set,
            batch_size=batch_size,
            drop_last=drop_last,
            num_workers=self.num_workers,
        )


class D4PMLightningModule(pl.LightningModule):
    def __init__(self, config, branch="eeg"):
        super().__init__()
        self.config = config
        self.branch = branch
        self.save_hyperparameters({"branch": branch, "config": config})

        feats = self.config["train"]["feats"]
        if branch == "eeg":
            base_model = DualBranchDenoisingModel(feats)
        else:
            base_model = DualBranchDenoisingModel_noise(feats)
        self.ddpm = DDPM(base_model, config, device="cpu")

    def training_step(self, batch, batch_idx):
        clean_batch, noisy_batch, label_batch = batch
        loss = self.ddpm(clean_batch, noisy_batch, label_batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=clean_batch.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        clean_batch, noisy_batch, label_batch = batch
        loss = self.ddpm(clean_batch, noisy_batch, label_batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=clean_batch.shape[0])
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config["train"]["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1500, gamma=0.1)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def run_lightning_training(args, branch):
    config_path = os.path.join("config", args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    artifact_types = parse_artifact_types(args.artifact_types)
    foldername = os.path.join("check_points", f"{'EEG' if branch == 'eeg' else 'Artifacts'}_{args.n_type}")
    os.makedirs(foldername, exist_ok=True)

    logger, log_file = _setup_logger(foldername, branch)
    logger.info("Start Lightning training")
    logger.info("Config: %s", config_path)
    logger.info("Artifacts: %s", artifact_types)
    logger.info("Log file: %s", log_file)

    data_module = D4PMDataModule(
        config=config,
        n_type=args.n_type,
        artifact_types=artifact_types,
        combin_num=args.combin_num,
        train_per=args.train_per,
        seed=args.seed,
        num_workers=args.num_workers,
        max_samples_per_artifact=args.max_samples_per_artifact,
        branch=branch,
    )
    model = D4PMLightningModule(config=config, branch=branch)

    csv_logger = CSVLogger(save_dir=foldername, name="csv_logs")
    tb_logger = TensorBoardLogger(save_dir=foldername, name="tb_logs")

    ckpt_callback = ModelCheckpoint(
        dirpath=foldername,
        filename="best-{epoch:04d}-{val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_callback = LearningRateMonitor(logging_interval="epoch")
    epoch_metrics_callback = EpochMetricsFileLogger(logger)

    accelerator = "gpu" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    if accelerator == "gpu" and ":" in args.device:
        devices = [int(args.device.split(":")[1])]
    else:
        devices = 1

    trainer = pl.Trainer(
        max_epochs=config["train"]["epochs"],
        accelerator=accelerator,
        devices=devices,
        logger=[csv_logger, tb_logger],
        callbacks=[ckpt_callback, lr_callback, epoch_metrics_callback],
        log_every_n_steps=args.log_every_n_steps,
        deterministic=args.deterministic,
    )
    trainer.fit(model, datamodule=data_module)

    final_path = os.path.join(foldername, "final.pth")
    torch.save(model.ddpm.state_dict(), final_path)
    logger.info("Saved final DDPM weights: %s", final_path)

    best_ckpt = ckpt_callback.best_model_path
    if best_ckpt and os.path.exists(best_ckpt):
        best_module = D4PMLightningModule.load_from_checkpoint(best_ckpt, config=config, branch=branch)
        best_path = os.path.join(foldername, "model.pth")
        torch.save(best_module.ddpm.state_dict(), best_path)
        logger.info("Saved best DDPM weights: %s", best_path)
    else:
        logger.warning("No best checkpoint generated, keep using final.pth for inference")

