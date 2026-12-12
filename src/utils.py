
"""Utility functions for ResNet50 training and experiment tracking.

This module contains the functions used to monitor training with
Weights & Biases, configure the learning rate scheduler and control
early stopping.

Functions:
- init_wandb: initialize a W&B run and save experiment settings.
- log_epoch: record training and validation metrics.
- finish_wandb: close the W&B run.
- get_scheduler: create the learning rate scheduler.
- EarlyStopping: stop training when validation loss stops improving.
"""

from pathlib import Path

import torch
import wandb

from src.config import *

def init_wandb(train_size, val_size):
    """Initialize W&B and record the model and training configuration."""

    # Store W&B files outside the project directory
    wandb_dir = Path.home() / "wandb-runs"
    wandb_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=WANDB_PROJECT,
        name=Path(CHECKPOINT_NAME).stem,
        dir=str(wandb_dir),
        config={
            "model": "resnet50",
            "training_strategy": "full_fine_tuning",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": NUM_EPOCHS,
            "random_seed": RANDOM_SEED,
            "train_samples": train_size,
            "validation_samples": val_size,
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
        },
    )

    return run


def log_epoch(run, epoch, train_loss, train_acc, val_loss, val_acc, learning_rate):
    """Log training and validation metrics after each epoch."""

    run.log({
        "train/loss": train_loss,
        "train/accuracy": train_acc,
        "val/loss": val_loss,
        "val/accuracy": val_acc,
        "train/learning_rate": learning_rate,
    }, step=epoch)


def finish_wandb(run):
    """Finish the current W&B experiment."""

    run.finish()


def get_scheduler(optimizer, mode, factor, patience,
                  threshold, threshold_mode, min_lr):
    """Create a ReduceLROnPlateau scheduler based on validation loss."""

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=factor,
        patience=patience,
        threshold=threshold,
        threshold_mode=threshold_mode,
        min_lr=min_lr,
    )


class EarlyStopping:
    """Stop training when validation loss does not improve for several epochs.

    The best validation loss is stored together with a counter of
    consecutive epochs without improvement.
    """

    def __init__(self, patience):
        self.patience = patience
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss):
        """Check validation loss and return improvement and stopping status."""

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            return True, False

        self.counter += 1
        return False, self.counter >= self.patience