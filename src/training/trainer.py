"""
PREDICT - Training Pipeline
Full training loop with mixed precision, gradient accumulation, and TensorBoard logging.
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics


class Trainer:
    """Training manager for segmentation models.

    Features:
        - Mixed precision training (AMP) for memory efficiency
        - Gradient accumulation for effective larger batch sizes
        - TensorBoard logging
        - Best model checkpointing (by validation Dice)
        - Learning rate scheduling
        - Early stopping
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Dict,
        scheduler: Optional[object] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.amp_enabled = train_cfg.get("amp", True)
        self.grad_accum_steps = train_cfg.get("gradient_accumulation", 1)
        self.eval_threshold = config["evaluation"].get("threshold", 0.5)

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=self.amp_enabled)

        # Directories
        self.checkpoint_dir = Path(config["paths"]["checkpoints"])
        self.log_dir = Path(config["paths"]["logs"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        # Tracking
        self.best_val_dice = 0.0
        self.epochs_no_improve = 0
        self.patience = train_cfg.get("early_stopping_patience", 15)
        self.history = {"train_loss": [], "val_loss": [], "val_dice": [], "lr": []}

        # Move model to device
        self.model = self.model.to(self.device)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict:
        """Full training loop.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.

        Returns:
            Training history dict.
        """
        print(f"\n{'='*60}")
        print(f"[PREDICT] Starting Training")
        print(f"{'='*60}")
        print(f"  Device: {self.device}")
        print(f"  Epochs: {self.epochs}")
        print(f"  AMP: {self.amp_enabled}")
        print(f"  Grad Accumulation: {self.grad_accum_steps}")
        print(f"  Early Stopping Patience: {self.patience}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()

            # Train
            train_loss = self._train_epoch(train_loader, epoch)

            # Validate
            val_loss, val_metrics = self._validate_epoch(val_loader, epoch)
            val_dice = val_metrics["dice"]

            # Learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Log
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_dice"].append(val_dice)
            self.history["lr"].append(current_lr)

            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("Metrics/val_dice", val_dice, epoch)
            self.writer.add_scalar("LR", current_lr, epoch)

            for name, value in val_metrics.items():
                self.writer.add_scalar(f"Metrics/val_{name}", value, epoch)

            elapsed = time.time() - epoch_start

            # Print progress
            print(
                f"Epoch {epoch:03d}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Dice: {val_dice:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Checkpointing
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self.epochs_no_improve = 0
                self._save_checkpoint(epoch, val_dice, is_best=True)
                print(f"  → New best model! Dice: {val_dice:.4f}")
            else:
                self.epochs_no_improve += 1

            # Save last checkpoint every 10 epochs
            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_dice, is_best=False)

            # Early stopping
            if self.epochs_no_improve >= self.patience:
                print(f"\n[PREDICT] Early stopping at epoch {epoch} "
                      f"(no improvement for {self.patience} epochs)")
                break

        self.writer.close()

        print(f"\n{'='*60}")
        print(f"[PREDICT] Training Complete!")
        print(f"  Best Val Dice: {self.best_val_dice:.4f}")
        print(f"{'='*60}")

        return self.history

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"Train Epoch {epoch}", leave=False)
        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)

            # Forward pass with AMP
            with autocast(enabled=self.amp_enabled):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss = loss / self.grad_accum_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.grad_accum_steps
            num_batches += 1
            pbar.set_postfix({"loss": f"{total_loss / num_batches:.4f}"})

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate_epoch(self, loader: DataLoader, epoch: int) -> tuple:
        """Run validation epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        all_metrics = []

        for batch in tqdm(loader, desc=f"Val Epoch {epoch}", leave=False):
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)

            with autocast(enabled=self.amp_enabled):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

            total_loss += loss.item()
            num_batches += 1

            # Compute metrics
            probs = torch.sigmoid(outputs)
            preds = (probs > self.eval_threshold).float()
            metrics = compute_metrics(preds, masks)
            all_metrics.append(metrics)

        avg_loss = total_loss / max(num_batches, 1)

        # Average metrics across batches
        avg_metrics = {}
        if all_metrics:
            for key in all_metrics[0]:
                avg_metrics[key] = np.mean([m[key] for m in all_metrics])

        return avg_loss, avg_metrics

    def _save_checkpoint(self, epoch: int, val_dice: float, is_best: bool):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_dice": val_dice,
            "best_val_dice": self.best_val_dice,
            "config": self.config,
            "history": self.history,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if is_best:
            path = self.checkpoint_dir / "best_model.pth"
        else:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"

        torch.save(checkpoint, path)

    @staticmethod
    def load_checkpoint(
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
    ) -> Dict:
        """Load a saved checkpoint.

        Args:
            checkpoint_path: Path to .pth file.
            model: Model to load weights into.
            optimizer: Optional optimizer to restore.
            device: Device to map to.

        Returns:
            Checkpoint dict with metadata.
        """
        device = device or torch.device("cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        print(f"[PREDICT] Loaded checkpoint from epoch {checkpoint['epoch']} "
              f"(Val Dice: {checkpoint['val_dice']:.4f})")

        return checkpoint


def build_optimizer(model: nn.Module, config: Dict) -> torch.optim.Optimizer:
    """Create optimizer from config."""
    train_cfg = config["training"]
    name = train_cfg.get("optimizer", "adamw")
    lr = train_cfg["learning_rate"]
    wd = train_cfg.get("weight_decay", 0.0001)

    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, weight_decay=wd, momentum=0.9, nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: Dict):
    """Create learning rate scheduler from config."""
    train_cfg = config["training"]
    name = train_cfg.get("scheduler", "cosine")

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6,
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5,
        )
    else:
        return None


if __name__ == "__main__":
    """CLI: Run training."""
    import sys

    from src.config import get_config, get_device, set_seed
    from src.models.model_factory import get_model
    from src.models.losses import get_loss_function
    from src.data.dataset import get_dataloaders
    from src.data.augmentation import get_train_transforms

    config = get_config()
    set_seed(config["training"]["seed"])
    device = get_device()

    # Model
    model = get_model(config)

    # Loss
    criterion = get_loss_function(config["training"]["loss"])

    # Optimizer + Scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # Data
    loaders = get_dataloaders(
        config,
        train_transform=get_train_transforms(config),
    )

    # Train
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        config=config,
        scheduler=scheduler,
        device=device,
    )

    history = trainer.fit(loaders["train"], loaders["val"])
