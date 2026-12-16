"""Centralized configuration for the XAI Counterfactuals project."""

from pathlib import Path        # Operating system-independent path management.
import torch                    # Detection of available computing devices.


# ------------------------------
# Paths
BASE_DIR = Path(__file__).resolve().parent.parent          # Project root directory.
DATA_DIR = BASE_DIR / "data"                               # Original real/fake dataset.
CHECKPOINT_DIR = BASE_DIR / "checkpoints"                   # Trained model weights.
RESULTS_DIR = BASE_DIR / "results"                         # Metrics, images and results.
CHECKPOINT_NAME = "resnet50_exp10_scheduler_earlystop.pth"  # Selected ResNet50 checkpoint.
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME


# ------------------------------
# Data and reproducibility
IMAGE_SIZE = 224                                # Image height and width in pixels.
NUM_CLASSES = 2                                 # Binary classification.
CLASS_NAMES = ["fake", "real"]                  # Class order: fake=0, real=1.
RANDOM_SEED = 42                                # Seed for reproducible experiments.


# ------------------------------
# ResNet50
BATCH_SIZE = 32                                 # Images per batch during ResNet50 training.
NUM_EPOCHS = 25                                 # Maximum number of training epochs.
LEARNING_RATE = 1e-5                            # ResNet50 learning rate.
WEIGHT_DECAY = 0.01                             # Weight decay strength used by the optimizer.
DROPOUT = 0.08                                  # Dropout probability in the classifier.

SCHEDULER_MODE = "min"                          # Reduce learning rate when the metric stops decreasing.
SCHEDULER_FACTOR = 0.5                          # Learning rate reduction factor.
SCHEDULER_PATIENCE = 2                          # Epochs without improvement tolerated by the scheduler.
SCHEDULER_THRESHOLD = 1e-4                      # Minimum significant improvement.
SCHEDULER_THRESHOLD_MODE = "rel"                # Threshold expressed in relative terms.
SCHEDULER_MIN_LR = 1e-7                         # Minimum learning rate.

EARLY_STOPPING_PATIENCE = 8                     # Epochs without improvement before stopping.


# ------------------------------
# Devices
if torch.cuda.is_available():                   # Prefer an NVIDIA GPU.
    DEVICE = torch.device("cuda")               # Use CUDA when available.
elif torch.backends.mps.is_available():         # Otherwise, check for Apple Silicon.
    DEVICE = torch.device("mps")                # Use MPS on compatible Macs.
else:                                           # If no compatible GPU is available.
    DEVICE = torch.device("cpu")                # Use the CPU.

PREDICTOR_DEVICE = DEVICE                       # Classifier device used in notebooks.

CFRL_DEVICE = torch.device(                     # Alibi 0.9.6 CFRL does not support MPS.
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------
# VAE and CFRL data preparation
VAE_MODEL_NAME = "stabilityai/sd-vae-ft-mse"                   # Pretrained autoencoder.
VAE_LATENT_SHAPE = (4, 28, 28)                                # Shape of the latent representation.
VAE_LATENT_DIM = 4 * 28 * 28                                  # Flattened latent dimension: 3136.
VAE_AUDIT_BATCH_SIZE = 8                                      # Batch size for VAE reconstruction checks.
CFRL_BUNDLE_DIR = BASE_DIR / "cfrl_transfer_20261130"           # Current CFRL data bundle.
CFRL_TRAINING_LATENTS_PATH = RESULTS_DIR / "cfrl_training_latents.npz"


# ------------------------------
# CFRL
CFRL_COEFF_SPARSITY = 7.5                         # Weight of the original-counterfactual distance.
CFRL_COEFF_CONSISTENCY = 10.0                     # Latent consistency weight (0 = disabled).
CFRL_REWARD_TYPE = "target_probability"          # Reward: predicted target-class probability.
# CFRL_REWARD_TYPE = "capped_target_probability"
CFRL_TARGET_PROBABILITY_THRESHOLD = None         # None when using the uncapped reward.


# Training
CFRL_TRAIN_STEPS = 30000                         # Training steps; 600 for future smoke tests.
CFRL_TRAIN_BATCH_SIZE = 8                        # Transitions per training batch.
CFRL_TRAIN_BUFFER_SIZE = 256                     # Replay buffer capacity in batches.
CFRL_EXPLORATION_STEPS = 100                     # Initial exploration steps.
CFRL_UPDATE_AFTER = 100                          # Steps before network updates begin.
CFRL_NUM_WORKERS = 0                             # Alibi data loading workers.


# Evaluation
CFRL_VAL_FRACTION = 0.10                         # Fraction reserved for validation.
CFRL_EVAL_SAMPLES = 16                           # Valid examples displayed, plus up to four failures.
CFRL_EVAL_PIXEL_THRESHOLD = 0.05                 # Threshold for identifying changed pixels.
CFRL_COLOR_HIST_SAMPLES = 100                     # Image pairs used for color histograms.

CFRL_LOG_EVERY = 10                              # JSONL and W&B logging frequency (updates).
CFRL_PRINT_EVERY = 100                           # Terminal summary printing frequency.


# Perceptual evaluation
CFRL_PERCEPTUAL_EVAL = True                      # Enable SSIM and LPIPS evaluation.
CFRL_PERCEPTUAL_BATCH_SIZE = 8                    # Batch size for perceptual evaluation.
CFRL_PERCEPTUAL_DEVICE = "cpu"                    # Device used for perceptual evaluation.


# ------------------------------
# Weights & Biases
WANDB_PROJECT = "xai-counterfactuals"             # W&B project name.
CFRL_WANDB_GROUP = "CFRL"                        # W&B experiment comparison group.
CFRL_USE_WANDB = True                            # Enable W&B logging.
CFRL_RUN_NAME = "cfrl_spars7cons10_32k_exp01"      # CFRL experiment identifier.