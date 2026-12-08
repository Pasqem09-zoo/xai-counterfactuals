
"""
Configuration parameters for the XAI Counterfactuals project.
"""

from pathlib import Path
import torch


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

CHECKPOINT_NAME = "resnet50_exp10_scheduler_earlystop.pth"
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME


# ============================================================
# WANDB
# ============================================================

WANDB_PROJECT = "xai-counterfactuals"


# ============================================================
# DATASET
# ============================================================

IMAGE_SIZE = 224
NUM_CLASSES = 2
CLASS_NAMES = ["fake", "real"]


# ============================================================
# RESNET50 TRAINING
# ============================================================

BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42
DROPOUT = 0.08

# Learning rate scheduler
SCHEDULER_MODE = "min"
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
SCHEDULER_THRESHOLD = 1e-4
SCHEDULER_THRESHOLD_MODE = "rel"
SCHEDULER_MIN_LR = 1e-7

# Early stopping
EARLY_STOPPING_PATIENCE = 8


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ResNet50 inference
PREDICTOR_DEVICE = DEVICE

# VAE audit
VAE_AUDIT_DEVICE = DEVICE

# Alibi CFRL 0.9.6: CUDA or CPU (no MPS)
CFRL_DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CFRL - VAE CONFIGURATION
# ============================================================

VAE_MODEL_NAME = "stabilityai/sd-vae-ft-mse"

VAE_LATENT_SHAPE = (4, 28, 28)
VAE_LATENT_DIM = 4 * 28 * 28

VAE_AUDIT_BATCH_SIZE = 8


# ============================================================
# CFRL - DATA
# ============================================================

VAE_AUDIT_PATH = RESULTS_DIR / "vae_audit_trainset.npz"

CFRL_SELECTION_PATH = RESULTS_DIR / "cfrl_train_selection.npz"

CFRL_NORMALIZATION_PATH = (
    RESULTS_DIR / "cfrl_latent_normalization.npz"
)

CFRL_TRAINING_LATENTS_PATH = (
    RESULTS_DIR / "cfrl_training_latents.npz"
)

# CFRL input dataset
CFRL_BUNDLE_DIR = BASE_DIR / "cfrl_transfer_20261130"       # TODO: AGGIORNARE IL MODO IN CUI CFRL PRENDE I DATI. deve essere tutto automatizzato in un unica cartella cosi quando lanci main.py non devi dirgli dove dere prendere i dati


# ============================================================
# CFRL - TRAINING OBJECTIVE
# ============================================================

CFRL_COEFF_SPARSITY = 7.5
CFRL_COEFF_CONSISTENCY = 0.0
CFRL_REWARD_TYPE = "target_probability"


# ============================================================
# CFRL - ALIBI PARAMETERS
# ============================================================

CFRL_EXPLORATION_STEPS = 100
CFRL_UPDATE_AFTER = 100
CFRL_NUM_WORKERS = 0


# ============================================================
# CFRL - PRELIMINARY / DEBUG EXPERIMENTS
# ============================================================

CFRL_DEBUG_BATCH_SIZE = 2
CFRL_DEBUG_TRAIN_STEPS = 2
CFRL_DEBUG_BUFFER_SIZE = 2

CFRL_PRELIMINARY_TRAIN_STEPS = 50
CFRL_TEST_COEFF_SPARSITY = 30.0


# ============================================================
# CFRL - MAIN TRAINING
# ============================================================

CFRL_TRAIN_STEPS = 600
CFRL_TRAIN_BATCH_SIZE = 8
CFRL_TRAIN_BUFFER_SIZE = 256

# logging
CFRL_LOG_EVERY = 10       # W&B e file JSONL
CFRL_PRINT_EVERY = 100    # Terminale

# Validation
CFRL_VAL_FRACTION = 0.10
CFRL_VAL_EVAL_SAMPLES = 64
CFRL_EVAL_SAMPLES = 8
CFRL_EVAL_PIXEL_THRESHOLD = 0.05

# Experiment tracking
CFRL_RUN_NAME = "cfrl_batch8_diag01"                                 # "cfrl_newreward_10kbatch8buffer256_exp01"
CFRL_USE_WANDB = True
CFRL_WANDB_GROUP = "CFRL"