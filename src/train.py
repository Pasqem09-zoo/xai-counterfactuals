
"""Training procedure for the ResNet50 real/fake classifier.

The model starts from ImageNet pretrained weights and is fine-tuned
on the real/fake face dataset.

Training includes:
- Cross-entropy loss and AdamW optimizer.
- Learning rate scheduling based on validation loss.
- Early stopping to prevent unnecessary training.
- Best checkpoint selection based on validation loss.
- Weights & Biases logging.
- Final evaluation on the independent test set.

Functions:
- evaluate_model: compute average loss and accuracy on a dataset.
- main: initialize the experiment, train the model and evaluate
  the best checkpoint.
"""

import random
import time

import numpy as np
import torch
import torch.nn as nn

from src.config import (
    DEVICE,
    RANDOM_SEED,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CHECKPOINT_PATH,
    SCHEDULER_MODE,
    SCHEDULER_FACTOR,
    SCHEDULER_PATIENCE,
    SCHEDULER_THRESHOLD,
    SCHEDULER_THRESHOLD_MODE,
    SCHEDULER_MIN_LR,
    EARLY_STOPPING_PATIENCE,
)
from src.dataset import get_dataloaders
from src.models import ResNet50Classifier
from src.utils import (
    init_wandb,
    log_epoch,
    finish_wandb,
    get_scheduler,
    EarlyStopping,
)


def evaluate_model(model, data_loader, criterion):
    """Compute average loss and accuracy on a validation or test set."""

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_images += batch_size

    average_loss = total_loss / total_images
    accuracy = total_correct / total_images

    return average_loss, accuracy


def main():
    """Train ResNet50, save the best checkpoint and evaluate on test data."""

    # Reproducibility
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    # Load dataset
    train_loader, val_loader, test_loader = get_dataloaders()

    # Initialize model
    model = ResNet50Classifier(pretrained=True).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = get_scheduler(
        optimizer,
        mode=SCHEDULER_MODE,
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=SCHEDULER_THRESHOLD,
        threshold_mode=SCHEDULER_THRESHOLD_MODE,
        min_lr=SCHEDULER_MIN_LR,
    )

    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE
    )

    # Print model configuration
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Device:", DEVICE)
    print("Model: ResNet50")
    print(f"Trainable parameters: {trainable_params:,}")
    print("Optimizer: AdamW")
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)

    # Prepare checkpoint directory
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Initialize Weights & Biases
    run = init_wandb(
        train_size=len(train_loader.dataset),
        val_size=len(val_loader.dataset),
    )

    # Training loop
    for epoch in range(NUM_EPOCHS):
        epoch_start = time.perf_counter()
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Forward and backward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Update training statistics
            batch_size = labels.size(0)
            train_loss += loss.item() * batch_size
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += batch_size

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # Validation
        val_loss, val_accuracy = evaluate_model(
            model, val_loader, criterion
        )

        epoch_time = time.perf_counter() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        # Log epoch results
        log_epoch(
            run,
            epoch=epoch + 1,
            train_loss=train_loss,
            train_acc=train_accuracy,
            val_loss=val_loss,
            val_acc=val_accuracy,
            learning_rate=current_lr,
        )

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # Save the best model based on validation loss
        improved, should_stop = early_stopping.step(val_loss)

        if improved:
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        # Update learning rate
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.2e} -> {new_lr:.2e}")

        if should_stop:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    print("\nTraining completed.")
    print("Best validation loss:", early_stopping.best_loss)

    # Load the best checkpoint
    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    # Final test evaluation
    test_loss, test_accuracy = evaluate_model(
        model, test_loader, criterion
    )

    print("\nFinal test results (best checkpoint):")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    finish_wandb(run)


if __name__ == "__main__":
    main()