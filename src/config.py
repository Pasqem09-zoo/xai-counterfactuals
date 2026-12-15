
"""Configurazione centralizzata del progetto XAI Counterfactuals."""

from pathlib import Path        # Gestione dei percorsi indipendente dal sistema operativo.
import torch                    # Rilevamento dei dispositivi disponibili.


# ------------------------------
# Percorsi
BASE_DIR = Path(__file__).resolve().parent.parent                   # Cartella principale del progetto.
DATA_DIR = BASE_DIR / "data"                                        # Dataset originale real/fake.
CHECKPOINT_DIR = BASE_DIR / "checkpoints"                           # Pesi dei modelli addestrati.
RESULTS_DIR = BASE_DIR / "results"                                  # Metriche, immagini e risultati.
CHECKPOINT_NAME = "resnet50_exp10_scheduler_earlystop.pth"          # Checkpoint scelto della ResNet50.
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME



# ------------------------------
# Dati e riproducibilita
IMAGE_SIZE = 224                                # Altezza e larghezza delle immagini in pixel.
NUM_CLASSES = 2                                 # Classificazione binaria.
CLASS_NAMES = ["fake", "real"]                  # Ordine delle classi: fake=0, real=1.
RANDOM_SEED = 42                                # Seed per rendere gli esperimenti riproducibili.



# ------------------------------
# ResNet50
BATCH_SIZE = 32                                 # Immagini per batch nel training della ResNet50.
NUM_EPOCHS = 25                                 # Numero massimo di epoche della ResNet50.
LEARNING_RATE = 1e-5                            # Learning rate della ResNet50.
WEIGHT_DECAY = 0.01                             # Penalizzazione L2 tramite optimizer.
DROPOUT = 0.08                                  # Probabilita di dropout nel classificatore.
SCHEDULER_MODE = "min"                          # Riduce il learning rate se la metrica non diminuisce.
SCHEDULER_FACTOR = 0.5                          # Fattore di riduzione del learning rate.
SCHEDULER_PATIENCE = 2                          # Epoche senza miglioramento prima della riduzione.
SCHEDULER_THRESHOLD = 1e-4                      # Miglioramento minimo considerato significativo.
SCHEDULER_THRESHOLD_MODE = "rel"                # Soglia espressa in termini relativi.
SCHEDULER_MIN_LR = 1e-7                         # Learning rate minimo.
EARLY_STOPPING_PATIENCE = 8                     # Epoche senza miglioramento prima dello stop.



# ------------------------------
# Dispositivi
if torch.cuda.is_available():                   # Preferisce una GPU NVIDIA.
    DEVICE = torch.device("cuda")               # Usa CUDA quando disponibile.
elif torch.backends.mps.is_available():         # Altrimenti verifica Apple Silicon.
    DEVICE = torch.device("mps")                # Usa MPS su Mac compatibili.
else:                                           # In assenza di GPU compatibili.
    DEVICE = torch.device("cpu")                # Usa la CPU.
PREDICTOR_DEVICE = DEVICE                       # Dispositivo del classificatore nei notebook.
CFRL_DEVICE = torch.device(                     # Alibi 0.9.6 CFRL non supporta MPS.
    "cuda" if torch.cuda.is_available() else "cpu"
)



# ------------------------------
# VAE e preparazione CFRL
VAE_MODEL_NAME = "stabilityai/sd-vae-ft-mse"                                        # Autoencoder pretrained.
VAE_LATENT_SHAPE = (4, 28, 28)                                                      # Forma della rappresentazione latente.
VAE_LATENT_DIM = 4 * 28 * 28                                                        # Dimensione del vettore latente: 3136.
VAE_AUDIT_BATCH_SIZE = 8                                                            # Batch per controlli VAE nel notebook.
CFRL_BUNDLE_DIR = BASE_DIR / "cfrl_transfer_20261130"                                                              # Bundle attuale.
CFRL_TRAINING_LATENTS_PATH = RESULTS_DIR / "cfrl_training_latents.npz"

# ------------------------------
# CFRL
CFRL_COEFF_SPARSITY = 7.5                       # Peso della distanza tra originale e counterfactual.
CFRL_COEFF_CONSISTENCY = 10.0                   # Peso della consistenza latente (0 = disattivata).
CFRL_REWARD_TYPE = "target_probability"         # Reward: probabilita predetta della classe target.
# CFRL_REWARD_TYPE = "capped_target_probability"
CFRL_TARGET_PROBABILITY_THRESHOLD = None        # None to use target_probability as reward.

# training
CFRL_TRAIN_STEPS = 30000                        # Step della run attuale; 600 per futuri test rapidi.
CFRL_TRAIN_BATCH_SIZE = 8                       # Transizioni usate per aggiornamento.
CFRL_TRAIN_BUFFER_SIZE = 256                    # Capacita del replay buffer in batch.
CFRL_EXPLORATION_STEPS = 100                    # Step iniziali di esplorazione.
CFRL_UPDATE_AFTER = 100                         # Step prima dell'avvio degli aggiornamenti.
CFRL_NUM_WORKERS = 0                            # Worker del caricamento dati Alibi.

# Evaluation
CFRL_VAL_FRACTION = 0.10                        # Frazione esclusa dal training per la validazione.
CFRL_VAL_EVAL_SAMPLES = 256                     # Immagini valutate al termine della run.
CFRL_EVAL_SAMPLES = 16                          # Esempi mostrati nella griglia visuale.
CFRL_EVAL_PIXEL_THRESHOLD = 0.05                # Soglia di variazione per considerare modificato un pixel.
CFRL_COLOR_HIST_SAMPLES = 100
CFRL_LOG_EVERY = 10                             # Frequenza dei log JSONL e W&B (aggiornamenti).
CFRL_PRINT_EVERY = 100                          # Frequenza delle stampe di riepilogo sul terminale.

# W&B
WANDB_PROJECT = "xai-counterfactuals"           
CFRL_WANDB_GROUP = "CFRL"                       # Gruppo W&B per confrontare esperimenti.
CFRL_USE_WANDB = True                           
CFRL_RUN_NAME = "cfrl_spars7cons10_32k_exp01"
