# Counterfactual Explanations for Face Classification using Reinforcement Learning

This project investigates counterfactual explanations for binary real/fake face classification. A ResNet50 classifier is trained to distinguish real FFHQ faces from StyleGAN2-generated images. Following the model-agnostic CFRL framework implemented in the Alibi package, an Actor-Critic agent based on Deep Deterministic Policy Gradient (DDPG) is trained to generate target-class counterfactuals in the latent space of a frozen, pretrained Stable Diffusion VAE, using classifier probabilities as reward and sparsity and consistency regularization. Since VAE reconstruction can alter the classifier's predictions, CFRL is trained on samples whose predicted class remains unchanged after reconstruction. Counterfactual validity and image changes are evaluated, while cross-generator generalization is further investigated on ADM-generated faces without retraining. Results demonstrate high target validity, while highlighting that successful prediction changes do not necessarily produce visually plausible or semantically meaningful explanations.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Theoretical Background](#2-theoretical-background)
3. [Methodology](#3-methodology)
4. [Dataset and Preprocessing](#4-dataset-and-preprocessing)
5. [Implementation and Pipeline](#5-implementation-and-pipeline)
6. [Experimental Setup](#6-experimental-setup)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Results and Discussion](#8-results-and-discussion)
9. [Cross-Generator Generalization](#9-cross-generator-generalization)
10. [Limitations and Conclusions](#10-limitations-and-conclusions)

---

# 1. Project Overview

<details>
<summary><b>How to run the project?</b></summary>

All commands must be executed from the project root directory.

### 1. Create and activate a virtual environment

The project uses Python 3.10.

```bash
python3.10 -m venv XAIvenv
source XAIvenv/bin/activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt -r requirements-alibi.txt
pip check
```

The project uses the PyTorch backend of Alibi.
TensorFlow is not required for the main pipeline.

To run the project without a Weights & Biases account:

```bash
export WANDB_MODE=disabled
```

### 3. Prepare the datasets

Download the FFHQ real images and StyleGAN2-generated fake
images separately and organize them as follows:

```text
data/
├── fake/
└── real/
```

The reported experiments use 5,000 images per class.

### 4. Train ResNet50

```bash
python -m src.train
```

The dataset is automatically divided into stratified
training (70%), validation (15%) and test (15%) partitions.
The best checkpoint is saved in `checkpoints/`.

### 5. Prepare CFRL training data

```bash
python -m src.cfrl.prepare_data
```

The script audits VAE reconstructions, selects a balanced
subset of correctly classified and reconstruction-stable
images, and saves the latent representations and metadata in:

```text
results/cfrl_training_latents.npz
```

The original images are not duplicated.

### 6. Train and evaluate CFRL

In `src/config.py`, set:

```python
CFRL_BUNDLE_DIR = None
```

Configure the desired training hyperparameters and select
a unique `CFRL_RUN_NAME`.

Run:

```bash
python main.py
```

The trained Actor, Critic and run configuration are saved
under `checkpoints/`.

Counterfactual images, evaluation metrics, visual examples,
color histograms, SSIM and LPIPS results are automatically
saved under `results/cfrl_evaluation/`.


### 7. Cross-generator generalization (optional)

Download the ADM-FFHQ-256 metadata:

```bash
curl -fL \
https://huggingface.co/datasets/kaikaiyao/ffhq-image-attribution/resolve/main/metadata/by_model/adm-ffhq-256.parquet \
-o /tmp/adm_metadata.parquet
```

Download the first 700 ADM-generated images:

```bash
for start in 0 100 200 300 400 500 600; do
    python download_adm.py "$start"
done
```

Select the trained Actor through `CFRL_RUN_NAME` in
`src/config.py` and run:

```bash
python -m src.cfrl.generalization
```

Both ResNet50 and CFRL are reused without additional training.


</details>

### 7. Cross-generator generalization

To evaluate generalization to an alternative image generator, download the ADM-FFHQ-256 subset:

```bash
for start in 0 100 200 300 400 500 600; do
    python download_adm.py "$start"
done
```

Run the cross-generator evaluation:

```bash
python -m src.cfrl.generalization
```

The evaluation reuses the trained ResNet50 and CFRL Actor without additional training. Results are saved under `results/cfrl_evaluation/`.

</details>



<details>
<summary><b>Project structure</b></summary>

```text
.
├── checkpoints/                   # Generated model checkpoints
│   ├── resnet50_exp10_scheduler_earlystop.pth
│   └── <run_name>/                 # CFRL training outputs
│       ├── actor.pth
│       ├── critic.pth
│       ├── run_config.json
│       ├── split_indices.npz
│       └── losses.jsonl
│
├── data/                          # Datasets, not tracked by Git
│   ├── adm_ffhq_256/               # ADM-generated faces (optional)
│   ├── fake/                       # StyleGAN2-generated faces
│   └── real/                       # Real FFHQ faces
│
├── docs/
│   └── figures/                    # Figures displayed in the README
│       ├── counterfactual_examples.png
│       ├── cielab_color_distribution.png
│       └── adm_counterfactual_examples.png
│
├── results/                        # Generated experimental results
│   ├── cfrl_training_latents.npz
│   └── cfrl_evaluation/
│       └── <run_name>/
│           ├── counterfactuals.npz
│           ├── evaluation_report.txt
│           ├── metrics.json
│           ├── examples.png
│           ├── color_histogram_2d_lab.png
│           ├── color_histogram_3d_lab.png
│           └── perceptual_evaluation/
│               ├── perceptual_summary.txt
│               ├── perceptual_metrics.json
│               └── perceptual_metrics_per_image.npz
│
├── src/
│   ├── __init__.py
│   ├── cfrl/
│   │   ├── __init__.py
│   │   ├── data.py                 # CFRL dataset loading
│   │   ├── evaluate.py             # Counterfactual evaluation
│   │   ├── evaluate_perceptual.py  # SSIM and LPIPS evaluation
│   │   ├── generalization.py       # Cross-generator evaluation
│   │   ├── models.py               # VAE and latent normalization
│   │   ├── predictor.py            # Classifier prediction interface
│   │   ├── prepare_data.py         # VAE audit and data preparation
│   │   ├── train.py                # CFRL training pipeline
│   │   └── utils.py                # CFRL utility functions
│   │
│   ├── config.py                   # Centralized configuration
│   ├── dataset.py                  # Dataset loading and preprocessing
│   ├── models.py                   # ResNet architectures
│   ├── train.py                    # ResNet50 training pipeline
│   └── utils.py                    # Training and logging utilities
│
├── cfrl_transfer_20261130/         # Optional private transfer bundle
├── wandb/                          # Local experiment logs
│
├── download_adm.py                 # ADM-FFHQ dataset download script
├── main.py                         # CFRL training entry point
├── requirements.txt                # Main dependencies
├── requirements-alibi.txt          # CFRL and perceptual evaluation dependencies
├── .gitignore
└── README.md
```

Datasets, model checkpoints, generated results, transfer bundles
and local experiment logs are excluded from Git.
The directory `docs/figures/` contains the selected figures
included in the repository for documentation purposes.

</details>

## Problem Statement

- **Task:** Binary classification of real and AI-generated face images

- **Classifier:** ResNet50 trained on real FFHQ and StyleGAN2-generated faces

- **Problem:** Deep learning classifiers operate as black boxes, making their decisions difficult to interpret

- **Approach:** Counterfactual explanations to identify image modifications that change the classifier's prediction

## Research Questions

1. Can CFRL generate counterfactual explanations that successfully change a classifier's predictions?

2. Can counterfactuals reveal whether a classifier relies on meaningful features or *spurious correlations* when distinguishing real and synthetic images?
3. Does high counterfactual validity correspond to visually plausible and semantically meaningful explanations?
4. Can CFRL generalize to images produced by an unseen generator?

---

# 2. Theoretical Background

## 2.1 Counterfactual Explanations [[3]](#ref-4)

Counterfactual explanations are **local model-agnostic** techniques used to understand the decisions of a black-box model. Given an input $x$, classified by a model $f(x)=y$, the objective is to find a modified instance $x_{CF}$ that produces a desired prediction $y_{target}$, while remaining as close as possible to the original input.

The problem can be expressed as:

$$
\min_{x_{CF}} d(x,x_{CF})
$$

subject to:

$$
f(x_{CF})=y_{target}.
$$

The central question is:

**What is the smallest change to the input that would alter the model's prediction?**

A desirable counterfactual should satisfy several properties:

| Property | Description |
|---|---|
| **Validity** | The counterfactual must produce the desired target prediction. |
| **Proximity** | It should remain as close as possible to the original instance. |
| **Sparsity** | Only a limited number of features should be modified. |
| **Plausibility** | The generated instance should remain consistent with the data distribution. |
| **Diversity** | Multiple counterfactuals may provide different ways to achieve the target prediction. |

> **Counterfactual Reasoning vs. Causal Inference**
>
> Counterfactual explanations should not be confused with causal explanations. Counterfactuals are used to investigate the behaviour of a predictive model, not to establish causal relationships in the real world.
>
> Identifying changes that alter a prediction does not imply that the modified features are causally responsible for an image being real or synthetic.

**Counterfactuals for images.** Applying these methods to images is particularly challenging. Unlike tabular data, where individual features often have a clear interpretation, images consist of high-dimensional pixel arrays. Small numerical changes in pixel values do not necessarily correspond to meaningful visual modifications.

## 2.2 Counterfactuals with Reinforcement Learning (CFRL) [[1]](#ref-1) [[2]](#ref-1)

Counterfactual generation is a **one-step Markov Decision Process (MDP)**: a single action generates a counterfactual, from which a reward is immediately obtained.
The framework introduces firstly a **pretrained autoencoder**.
Rather than directly modifying the original image, the counterfactual generator operates in the latent space in a **low-dimensional space**. 

Two neural networks are trained simultaneously:

- **Actor** $\mu_{\theta}$: generates the latent representation of the counterfactual.
- **Critic** $Q_{\phi}$: estimates the reward associated with a given state-action pair.

During training, the generated counterfactual is evaluated by the **black-box classifier.** Its prediction provides the **reward signal,** encouraging the Actor to produce instances belonging to the desired target class.

The Actor is trained using **Deep Deterministic Policy Gradient (DDPG)**, an off-policy Actor-Critic algorithm designed for continuous action spaces.

#### State and action

Given an original image $x$, its latent representation $z = E(x)$, its predicted class $y_M$ and the desired target class $y_T$, the state is defined as:

$$
s = (z,y_M,y_T)
$$

The Actor receives the state and generates the action, corresponding to the latent representation of the counterfactual:

$$
a = z_{CF} = \mu_{\theta}(s)
$$

A `tanh` activation restricts the Actor's output to the interval $[-1,1]$. The generated latent representation is then decoded into the image space:

$$
x_{CF} = D(z_{CF})
$$

#### Exploration and reward

During the initial exploration steps, actions are sampled uniformly from the latent space. Subsequently, Gaussian noise is added to the Actor's output to encourage exploration:

$$
\tilde{z}_{CF} =
\operatorname{clip}
\left(\mu_{\theta}(s)+\epsilon,-1,1\right)
$$

$$
\epsilon \sim \mathcal{N}(0,\sigma^2 I)
$$

The resulting counterfactual is decoded and evaluated by the black-box classifier. A reward is computed from its prediction:

$$
R = r(f(D(\tilde{z}_{CF})),y_T)
$$


Each experience $(x,s,\tilde{z}_{CF},R)$ is stored in a **replay buffer** $\mathcal{D}$, from which $B$ batches are randomly sampled during training.

#### Critic optimization

The Critic learns to approximate the relationship between the state, the action and the resulting reward:

$$
Q_{\phi}(s,a)
\approx
\mathbb{E}[R\mid s,a]
$$

Its parameters are optimized by minimizing the Mean Squared Error between the estimated reward and the reward actually obtained by querying the classifier:

$$
\mathcal{L}_{Critic}(\phi)
=
\frac{1}{|B|}
\sum_{i\in B}
\left(
Q_{\phi}(s_i,\tilde{z}_{CF,i})-R_i
\right)^2
$$

$$
\phi \leftarrow
\phi-\eta_Q\nabla_{\phi}\mathcal{L}_{Critic}
$$

The Critic therefore acts as a differentiable approximation of the reward function.

#### Actor optimization

The Actor is optimized to generate counterfactual representations that maximize the reward estimated by the Critic (negative average Q-value estimated by the Critic
over a batch of $B$ samples):

$$
\mathcal{L}_{max}(\theta)
=
-\frac{1}{|B|}
\sum_{i\in B}
Q_{\phi}(s_i,\mu_{\theta}(s_i))
$$

However, maximizing the reward alone does not ensure that the generated counterfactual remains close to the original instance or is consistent with the learned latent representation. Two additional regularization terms are therefore introduced.

**Sparsity loss**

For continuous features, such as image pixels, an $L_1$-based distance penalizes the magnitude of the modifications between the original image and its counterfactual:

$$
\mathcal{L}_{sparsity}
=
\frac{1}{|B|}
\sum_{i\in B}
d_1(x_i,x_{CF,i})
$$

**Consistency loss**

The generated counterfactual is encoded again to verify whether its latent representation is consistent with the representation originally produced by the Actor; it encourages in-distribution solutions:

$$
\mathcal{L}_{consistency}
=
\frac{1}{|B|}
\sum_{i\in B}
\left\|
E(D(z_{CF,i}))-z_{CF,i}
\right\|_2^2
$$

**Overall Actor loss**

The final optimization objective combines the three components:

$$
\boxed{
\mathcal{L}_{Actor}
=
\mathcal{L}_{max}
+
\lambda_s\mathcal{L}_{sparsity}
+
\lambda_c\mathcal{L}_{consistency}
}
$$

The Actor parameters are updated through gradient descent:

$$
\theta \leftarrow
\theta-\eta_{\mu}\nabla_{\theta}\mathcal{L}_{Actor}
$$

### Training Procedure

The complete training procedure can be summarized as follows:

**Initialization**

- Load the pretrained and frozen Encoder, Decoder and classifier.
- Randomly initialize the Actor and Critic networks.
- Initialize the replay buffer $\mathcal{D}$.

**For each training step:**

| Step | Operation |
|---|---|
| 1. Sampling | Sample a batch of original images $x$ and target classes $y_T$. |
| 2. Encoding | Compute $z=E(x)$ and the original predicted class $y_M$. |
| 3. State construction | Construct $s=(z,y_M,y_T)$. |
| 4. Action | Generate the counterfactual latent representation $z_{CF}=\mu_{\theta}(s)$. |
| 5. Exploration | Sample random actions during initial exploration; subsequently add Gaussian noise to the Actor's output. |
| 6. Decoding | Generate the counterfactual image $x_{CF}=D(\tilde{z}_{CF})$. |
| 7. Reward | Query the classifier and compute the reward $R$. |
| 8. Replay buffer | Store the experience in $\mathcal{D}$. |
| 9. Critic update | Sample experiences from $\mathcal{D}$ and minimize $\mathcal{L}_{Critic}$. |
| 10. Actor update | Generate new actions for the sampled states and minimize $\mathcal{L}_{Actor}$. |



### Counterfactual Generation Procedure

Once CFRL has been trained, counterfactual explanations can be generated without further optimization. Each counterfactual is obtained through a **single forward pass.** The trained Actor directly generates counterfactual representations.

**Input:** Original image $x$, target class $y_T$, classifier $M$.

**Output:** Counterfactual image $x_{CF}$.

1. Load pretrained Encoder $E$, Decoder $D$ and trained Actor $\mu_\theta$.
2. Compute latent representation: $z=E(x)$.
3. Compute original prediction: $y_M=M(x)$.
4. Generate counterfactual latent representation:

   $$z_{CF}=\mu_\theta(z,y_M,y_T)$$

5. Decode the counterfactual:

   $$x_{CF}=D(z_{CF})$$



---

# 3. Methodology

## 3.1 Overall Architecture

The project combines three main components:

- **ResNet50:** binary classifier distinguishing real and synthetic faces
- **Stable Diffusion VAE:** pretrained encoder-decoder used to represent images in a latent space
- **CFRL (DDPG Actor-Critic):** generates counterfactual latent representations

During CFRL training, the pretrained ResNet50 and VAE remain frozen, while the Actor and Critic are optimized.

```text
Dataset (FFHQ + StyleGAN2)
          |
          v
      ResNet50  <-------  Pretrained VAE
     Classifier           Encoder/Decoder
          |                     |
          +----------+----------+
                     |
              VAE Reconstruction
                    Check
                     |
                     v
             Selected Training Data
                     |
                     v
                CFRL Training
               (Actor-Critic)
                     |
          +----------+----------+
          |                     |
        Actor                 Critic
          |                     ^
          v                     |
     Counterfactual             |
       Latent z_CF -------------+
          |                     |
          v                     |
       VAE Decoder              |
          |                     |
          v                     |
    Counterfactual Image        |
          |                     |
          v                     |
       ResNet50                 |
          |                     |
          v                     |
        Reward                  |
          |                     |
          v                     |
        Critic Loss ------------+
```

## 3.2 ResNet50 Classifier [[8]](#ref-15)

- **Architecture:** ResNet50 pretrained on ImageNet
- **Input:** RGB images, $224 \times 224$
- **Classifier head:** Dropout ($p=0.08$) + Linear ($2048 \rightarrow 2$)
- **Fine-tuning:** Full fine-tuning (all layers trainable)
- **Loss:** Cross-Entropy
- **Optimizer:** AdamW ($lr=10^{-5}$, weight decay $=0.01$)
- **Batch size:** 32
- **Maximum epochs:** 25
- **Learning rate scheduler:** ReduceLROnPlateau (factor $=0.5$, patience $=2$)
- **Early stopping:** Patience $=8$, based on validation loss

- **Dataset split:** Stratified 70% / 15% / 15% (train / validation / test)
- **Output:** Softmax probabilities for the two classes

## 3.3 Pretrained VAE [[6]](#ref-15)

- **Model:** Stable Diffusion VAE
- **Architecture:** pretrained AutoencoderKL (Encoder + Decoder)
- **Input:** RGB images, $3 \times 224 \times 224$, normalized from $[0,1]$ to $[-1,1]$
- **Latent representation:** $4 \times 28 \times 28 = 3136$ features (48 times fewer values than the original image)
- **Encoding:** posterior mean
- **Latent normalization:** feature-wise min-max normalization using training-set statistics
- **Decoding:** inverse latent normalization followed by VAE reconstruction
- **Training:** Encoder and Decoder frozen; no fine-tuning
- **Sample selection:** only correctly classified images are stored

- **Class balancing:** equal number of fake and real samples, selected using a fixed random seed
- **Output:** selected latent representations, labels and original image indices


## 3.4 CFRL Implementation

- **Framework:** `alibi.explainers.CounterfactualRL`

| Operation | Tensor shape |
|---|---|
| Input RGB images (NHWC) | $(N,224,224,3)$ |
| Encoder preprocessing (NCHW) | $(N,3,224,224)$ |
| VAE encoding (posterior mean) | $(N,4,28,28)$ |
| Flatten | $(N,3136)$ |
| Latent normalization | $(N,3136)$ |

where $N$ is the batch size. The pretrained VAE reduces the
spatial resolution by a factor of 8 and produces four latent
channels, resulting in a latent dimensionality of:

$$
d_z = 4 \times 28 \times 28 = 3136
$$

- **Actor input (state):** 3,140-dimensional vector:
  - Original normalized latent representation (3,136 features)
  - Original predicted class $y_M$ (2-dimensional one-hot encoding)
  - Target class $y_T$ (2-dimensional one-hot encoding)

- **Actor output (action):** 3,136-dimensional normalized latent representation $z_{CF}$

- **Critic input:** concatenation of state and action (6,276 features)

- **Critic output:** scalar Q-value, $Q(s,a)$

- **Decoder:** `NormalizedDecoder` + `VAEDecoder` + `decoder_inv_preprocessor`: normalized latent vector $\rightarrow$ denormalized latent $\rightarrow$ decoded image (NCHW) $\rightarrow$ RGB image (NHWC).

- **Reward function:** `get_cfrl_reward(CFRL_REWARD_TYPE)`

- **Consistency loss:** custom `latent_consistency_loss` (MSE)

- **Training:** `CounterfactualRL.fit()`

- **Frozen components:** pretrained ResNet50 and VAE. Only Actor and Critic are optimized



# 4. Experimental Setup [[9]](#ref-15)

All experiments were tracked using **Weights & Biases (W&B).** Training configurations, learning curves and evaluation metrics were logged to the same project.

## 6.1 Hardware and Software Environment

**Computational environment:**
- **Server:** University of Florence (UniFi)
- **GPUs:** 2 × NVIDIA RTX A2000 (12 GB VRAM each)
- **NVIDIA driver:** 555.42.06
- **CUDA (driver-reported):** 12.5

**Software versions:**
- **Python:** 3.10.12
- **PyTorch:** 2.14.1+cu126
- **Torchvision:** 0.29.1+cu126
- **CUDA (PyTorch build):** 12.6
- **Alibi:** 0.9.6
- **Diffusers:** 0.35.2
- **Weights & Biases:** 0.31.2
- **NumPy:** 1.26.4
- **Scikit-learn:** 1.7.2

## 6.2 Dataset and Data Preparation

- **Dataset:** FFHQ real images and StyleGAN2-generated fake images (10000) [[4]](#ref-1) [[5]](#ref-1)
- **Classes:** fake (0), real (1)
- **Image resolution:** 224 × 224 RGB
- **ResNet50 split:** stratified 70/15/15 (training, validation, test)
- **VAE reconstruction audit:** performed on the ResNet50 training split using `src/cfrl/prepare_data.py`
- **CFRL dataset:** correctly classified and reconstruction-stable images, selected and balanced between classes
- **CFRL split:** stratified 90/10 (training, validation)
- **Random seed:** 42

## 6.3 ResNet50 Training Configuration

- **Initialization:** ImageNet-pretrained ResNet50, full fine-tuning
- **Optimizer:** AdamW
- **Loss:** Cross-Entropy
- **Learning rate:** $10^{-5}$
- **Weight decay:** 0.01
- **Batch size:** 32
- **Maximum epochs:** 25
- **Dropout:** 0.08
- **Scheduler:** ReduceLROnPlateau (factor 0.5, patience 2)
- **Early stopping:** patience 8, based on validation loss
- **Checkpoint selection:** lowest validation loss

## 6.4 CFRL Training Configuration

- **Framework:** Alibi CounterfactualRL (PyTorch backend)
- **Pretrained VAE:** `stabilityai/sd-vae-ft-mse` (frozen)
- **Reward:** continuous target-class probability (`target_probability`)
- **Sparsity coefficient:** $\lambda_s = 7.5$
- **Consistency coefficient:** $\lambda_c = 10.0$
- **Batch size:** 8
- **Replay buffer:** 256 batches
- **Exploration steps:** 100
- **Update after:** 100 steps
- **Random seed:** 42

## 6.5 Experimental Runs

- **cfrl_spars7cons10_20k_exp02:** continuous target probability, 20,000 training steps
- **cfrl_newrewardcapped_spars7cons10_20k_exp02:** target probability reward with a 0.60 threshold, 20,000 training steps
- **cfrl_spars7cons10_32k_exp01:** original continuous reward, extended training to 32,000 steps

**Saved outputs:** evaluation metrics (`metrics.json`), counterfactual examples (`examples.png`) and generated counterfactual arrays (`counterfactuals.npz`), under `results/cfrl_evaluation/`.

---

# 7. Evaluation Metrics

## 7.1 Classifier Performance

The ResNet50 classifier is evaluated using **Cross-Entropy Loss** and **Accuracy**, computed on the training, validation and test sets.

**Accuracy** measures the proportion of correctly classified images:

$$
Accuracy=\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}(\hat{y}_i=y_i)
$$


## 7.2 Counterfactual Validity

Validity measures the proportion of generated counterfactuals successfully classified into the class opposite to the original image's predicted class.

For each original image, the target class is defined as the opposite of the ResNet50 prediction:

$$
y_T^{(i)} = 1-\hat{y}^{(i)}
$$

where $\hat{y}^{(i)}$ is the class predicted for the original image (0 = fake, 1 = real).

A counterfactual is considered valid if the ResNet50 prediction matches the target class:

$$
Validity=\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\left(\hat{y}_{CF}^{(i)}=y_T^{(i)}\right)
$$

where $\hat{y}_{CF}^{(i)}$ is the class predicted for the generated counterfactual.

- **Range:** $[0,1]$.
- **Best:** 1 (all counterfactuals successfully change the predicted class).
- **Worst:** 0 (none of the counterfactuals reach the target class).

Validity is also computed separately for fake and real target classes.

## 7.3 Target Confidence

Target Confidence measures the average probability assigned by the ResNet50 to the target class across all generated counterfactuals, regardless of whether they are successfully classified into that class.

$$
TC=\frac{1}{N}\sum_{i=1}^{N}
p_{CF}^{(i)}(y_T^{(i)})
$$

where $p_{CF}^{(i)}(y_T^{(i)})$ is the probability assigned to the target class $y_T^{(i)}$ for the generated counterfactual $x_{CF}^{(i)}$.

- **Range:** $[0,1]$.
- **Best:** 1 (maximum probability assigned to the target class).
- **Worst:** 0 (zero probability assigned to the target class).

Wandb:
- **`train/target_probability_real`:** average probability assigned by the ResNet50 to the REAL class for counterfactuals targeting REAL
- **`train/target_probability_fake`:** average probability assigned by the ResNet50 to the FAKE class for counterfactuals targeting FAKE
- **`train/target_probability`:** overall average target-class probability across both groups


## 7.4 Sparsity and Pixel Distances

Pixel-level metrics quantify the visual differences between original images and their counterfactuals. Images are represented with RGB values normalized to $[0,1]$.

**Pixel L1 (Mean Absolute Error)** measures the average absolute difference across all pixels and colour channels:

$$
L1=\frac{1}{NHWC}
\sum_{i,h,w,c}|x_{i,h,w,c}-x'_{i,h,w,c}|
$$

- **Range:** $[0,1]$.
- **Best:** 0 (identical images).
- **Worst:** 1 (maximum possible difference).

**Pixel RMSE (Root Mean Squared Error)** measures the root mean squared difference, assigning greater weight to larger pixel changes:

$$
RMSE=\sqrt{
\frac{1}{NHWC}
\sum_{i,h,w,c}(x_{i,h,w,c}-x'_{i,h,w,c})^2
}
$$

- **Range:** $[0,1]$.
- **Best:** 0.
- **Worst:** 1.


## 7.5 Structural Similarity Index (SSIM)

SSIM is a full-reference metric that measures image similarity
by comparing **local luminance, contrast and structural
information,** rather than relying exclusively on absolute
pixel differences.

For two corresponding image patches $x$ and $x'$:

$$
SSIM(x,x') =
\frac{(2\mu_x\mu_{x'}+C_1)(2\sigma_{xx'}+C_2)}
{(\mu_x^2+\mu_{x'}^2+C_1)(\sigma_x^2+\sigma_{x'}^2+C_2)}
$$

where:

- $\mu_x,\mu_{x'}$: mean pixel intensities.
- $\sigma_x^2,\sigma_{x'}^2$: pixel intensity variances.
- $\sigma_{xx'}$: covariance between the two patches.
- $C_1,C_2$: constants ensuring numerical stability.

Local SSIM scores are aggregated to obtain an image-level
similarity score. The final metric is averaged across all
original-counterfactual image pairs.

- **Range:** $[-1,1]$ (theoretical).
- **Best:** 1 (identical images).
- **Worst:** -1.

SSIM provides information about **structural preservation that
is not directly captured by pixel-wise distances,** although
it does not explicitly measure semantic similarity.


## 7.6 Learned Perceptual Image Patch Similarity (LPIPS)

LPIPS is a full-reference perceptual distance that **compares
images through feature representations extracted from a
pretrained convolutional neural network.**

1. The original and counterfactual images are independently
   processed by the same frozen pretrained CNN (AlexNet)

2. Feature maps are extracted from several intermediate layers,
   capturing visual characteristics at different levels of
   representation

3. Weighted squared differences between the corresponding
   feature representations are computed

**AlexNet is used exclusively as a feature extractor** and does
not generate or modify images.
Unlike Pixel L1 and RMSE, LPIPS compares images in a learned
feature space rather than directly comparing RGB intensities.
A value of zero indicates identical weighted feature
representations, but does not necessarily imply pixel-wise
identity. LPIPS values should not be interpreted as percentages.

$$
LPIPS(x,x') =
\sum_l \frac{1}{H_lW_l}
\sum_{h,w}
\left\|
w_l \odot
\left(
\hat{F}_l(x)_{hw}-
\hat{F}_l(x')_{hw}
\right)
\right\|_2^2
$$

where:

- $\hat{F}_l(x)$: channel-normalized feature representation
  extracted from layer $l$.
- $H_l,W_l$: spatial dimensions of the feature maps.
- $w_l$: learned perceptual weights.
- $\odot$: element-wise multiplication.

In this project, a pretrained AlexNet is used as the feature
extractor. LPIPS distances are computed for each image pair
and averaged over the evaluation dataset.

- **Range:** $[0,+\infty)$.
- **Best:** 0 (identical images).
- **Worst:** no fixed upper bound.

Lower LPIPS values indicate greater perceptual similarity,
but do not guarantee image realism or semantic consistency.





## 7.8 Color Distribution Analysis

The 2D histograms compare the chromatic distributions of original and counterfactual images in the CIELAB color space.

- **a\*:** green-red component.
- **b\*:** blue-yellow component.
- **Color intensity:** relative frequency of pixels in each bin (logarithmic scale).

**Sampling and aggregation:** 100 image pairs are randomly selected (seed = 42) from the 256 images in the CFRL validation set. All pixels from the **100 original images are pooled** to compute one histogram; the same procedure is applied to the counterfactual images.

Each histogram uses 64 bins per axis (4096 bins in total) and is independently normalized:

$$
H_{jk}=\frac{n_{jk}}{\sum_{j=1}^{64}\sum_{k=1}^{64}n_{jk}}
$$

where $n_{jk}$ is the number of pixels falling into bin $(j,k)$. Frequencies therefore sum to 1 for each histogram.

The comparison provides a global overview of chromatic changes, but does not capture luminance (L*), spatial information or image structure.





# 8. Results and Discussion

## 8.1 ResNet50 Classification Results

The **dataset** consists of 10,000 face images (224 × 224 pixels), equally divided into 5,000 real FFHQ images and 5,000 fake images generated using StyleGAN2.

A stratified split (random seed = 42) was applied:
- **Training:** 7,000 images (3,500 per class).
- **Validation:** 1,500 images (750 per class).
- **Test:** 1,500 images (750 per class).

Random **horizontal flipping** was applied only during training.

| Dataset Split | Samples | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Training | 7,000 | 100.00% | 100.00% | 100.00% | 100.00% | 
| Validation | 1,500 | 91.87% | 91.94% | 91.87% | 91.86% |
| Test | 1,500 | 92.47% | 92.62% | 92.47% | 92.46% |
**Test Confusion Matrix**

| Real / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 716 | 34 |
| Real | 79 | 671 |

**W&B:** [ResNet50](https://forge.coreweave.com/wandb/pasqem-university-of-florence/xai-counterfactuals/runs/pm04gtzz)


## 8.2 CFRL Experimental Results

The CFRL dataset was constructed through the following steps:

1. **Initial dataset:** select exclusively the original
   7,000-image training partition

2. **VAE reconstruction:** encode and reconstruct each image
   using the pretrained VAE

3. **Image selection:** retain only images correctly classified
   by ResNet50 both before and after VAE reconstruction

4. **Class balancing:** randomly sample the two classes to obtain
   a balanced dataset of **4,404 images**, consisting of
   2,202 Fake and 2,202 Real images

5. **Dataset splitting:** perform a stratified 90/10 split
   to obtain the CFRL training and evaluation partitions

**Different reward configurations** were compared to evaluate their impact on counterfactual generation.
The continuous target probability reward was compared with a capped reward requiring a target probability threshold of 0.60. Both preliminary experiments used 20,000 training steps, with sparsity and consistency coefficients set to 7.5 and 10, respectively. It was selected the **continuous reward.**

| Configuration | Reward | Steps | Validity | Target Confidence | Pixel L1 | Pixel RMSE |
|---|---|---:|---:|---:|---:|---:|
| Continuous reward | Target probability | 20k | 99.22% | 95.51% | 0.0802 | 0.1146 |
| Capped reward | Threshold 0.60 | 20k | 92.58% | 84.76% | 0.0806 | 0.1152 |

---


The final configuration was evaluated on 256 images
from the held-out CFRL validation partition.

| Metric | Final Result | Interpretation |
|---|---:|---|
| Validity | 99.22% | Percentage of counterfactuals reaching the requested target class |
| Target Confidence | 95.83% | Average probability assigned to the target class |
| Pixel L1 | 0.0786 | Mean absolute pixel difference |
| Pixel RMSE | 0.1126 | Root mean squared pixel difference |
| Pixel L1 (valid only) | 0.0786 | Mean absolute pixel difference on valid counterfactuals |
| SSIM | 0.5106 | Structural similarity between original and counterfactual images |
| LPIPS | 0.4412 | Perceptual distance based on pretrained AlexNet features |

**Class-specific test results**

| Target Class | Samples | Validity | Target Confidence |
|---|---:|---:|---:|
| Fake | 132 | 99.24% | 93.59% |
| Real | 124 | 99.19% | 98.21% |
| **Overall** | **256** | **99.22%** | **95.83%** |

**W&B:** [CFRL](https://forge.coreweave.com/wandb/pasqem-university-of-florence/xai-counterfactuals/runs/ckwbrkb3?nw=nwuserpasqem)


## 8.4 Counterfactual Examples

The following figure shows randomly selected valid counterfactuals
generated by CFRL, followed by up to unsuccessful examples. Each example displays:

- **Original:** input image.
- **Counterfactual:** generated image, target probability estimated
  by ResNet50 and validity (OK/FAIL).
- **Difference ×3:** absolute pixel-wise difference between the
  original and counterfactual images, computed independently
  for each RGB channel.

The difference map is multiplied by three and clipped to [0, 1]
to make subtle modifications more visible. **Black pixels indicate no change, while brighter pixels indicate larger differences.**


![Counterfactual Examples](docs/figures/counterfactual_examples.png)

*Figure: Original and generated counterfactual images, including
both successful and unsuccessful examples.*

## 8.5 Color Distribution Analysis

The following figure compares the aggregated CIELAB chromatic
distributions of original and counterfactual images.

![CIELAB Color Distribution](docs/figures/cielab_color_distribution.png)

*Figure: 2D histograms of the a* and b* channels, computed over
100 randomly selected image pairs from the CFRL validation set.*

The counterfactual distribution appears more concentrated,
suggesting reduced global chromatic variability. However, this
analysis does not preserve spatial information and cannot
establish perceptual similarity.

---

# 9. Cross-Generator Generalization

This experiment investigates whether the trained ResNet50 classifier and CFRL Actor generalize to images produced by an unseen generator.

## 9.2 ADM-FFHQ-256 Dataset [[7]](#ref-1)

The images were obtained from ADM-FFHQ-256 subset, which contains 10,000
synthetic facial images generated by a diffusion model.

The first 700 images were selected for evaluation. Each image has
an original resolution of 256 × 256 pixels and was resized to
224 × 224 pixels before inference.


## 9.3 ResNet50 Results

| Metric | Value |
|---|---:|
| Total samples | 700 |
| Correctly classified as fake | 388 |
| Incorrectly classified as real | 312 |
| Fake detection rate | 55.43% |
| False negative rate | 44.57% |

The fake detection rate decreases from 95.47% on the original
test set to 55.43% on ADM-generated images, indicating limited
generalization to the unseen generator.


## 9.4 CFRL Generalization Results

Counterfactuals were generated for all 388 ADM images correctly
classified as fake, using real as the target class.

| Metric | Value | Interpretation |
|---|---:|---|
| Validity | 99.48% | Percentage of counterfactuals reaching the requested target class |
| Target Confidence | 95.53% | Average probability assigned to the target class |
| Pixel L1 | 0.0847 | Mean absolute pixel difference |
| Pixel RMSE | 0.1168 | Root mean squared pixel difference |

Despite the limited generalization performance of ResNet50,
the CFRL Actor successfully changes the predicted class
for 386 out of 388 eligible images, without additional training.

![ADM Counterfactual Examples](docs/figures/adm_counterfactual_examples.png)


---

# 10. Conclusions

## 10.1 Limitations

- **Spurious correlations:** the ability
  of CFRL to induce real-class predictions through visually
  degraded counterfactuals, together with the poor generalization
  to ADM-generated images, suggests that ResNet50 may rely on
  spurious correlations and dataset-specific visual features
  rather than robust indicators of image authenticity

- **Cross-generator generalization:** ResNet50 showed limited
  generalization to ADM images

- **Limited counterfactual diversity:** the deterministic Actor
  produces a single counterfactual for a fixed input and target,
  preventing the exploration of alternative explanations

- Successfully changing the classifier's prediction
does not guarantee image realism, semantic consistency or
causal interpretability

- **Counterfactual quality:** despite the high reconstruction
  quality of the pretrained VAE, latent-space modifications
  introduced by the CFRL Actor may produce blurred images despite a good decoder

- **Actor architecture:** the CFRL Actor is implemented as an
  MLP, without explicitly exploiting the spatial structure like a CNN


## 10.3 Future Developments

- Improving semantic reconstruction quality through more expressive
  Alibi Actor

- Incorporating structural and perceptual similarity directly
  into the CFRL reward

- Evaluating additional classifiers

- Introducing the *conditioning vector* to improve variability between the same counterfactual

---

# References

<a id="ref-1"></a>
[1] Samoilescu, R.-F., Van Looveren, A., & Klaise, J. (2021). [*Model-agnostic and Scalable Counterfactual Explanations via Reinforcement Learning*](https://arxiv.org/abs/2106.02597). arXiv:2106.02597. PDF.

<a id="ref-2"></a>
[2] Seldon Technologies. [*Alibi Explain – Counterfactuals with Reinforcement Learning (CFRL)*](https://docs.seldon.ai/alibi-explain/explanations/methods/cfrl). Alibi Documentation.

<a id="ref-4"></a>
[3] Molnar, C. [*Interpretable Machine Learning – Counterfactual Explanations*](https://christophm.github.io/interpretable-ml-book/counterfactual.html). Online Book.

<a id="ref-5"></a>
[4] NVIDIA Research. [*StyleGAN2 – Official Implementation*](https://github.com/NVlabs/stylegan2). GitHub Repository.

<a id="ref-6"></a>
[5] NVIDIA Research. [*Flickr-Faces-HQ (FFHQ) Dataset*](https://github.com/NVlabs/ffhq-dataset). GitHub Repository.

<a id="ref-7"></a>
[6] Stability AI. [*SD-VAE-FT-MSE*](https://huggingface.co/stabilityai/sd-vae-ft-mse). Hugging Face Model Repository.

<a id="ref-8"></a>
[7] kaikaiyao. [*FFHQ Image Attribution*](https://huggingface.co/datasets/kaikaiyao/ffhq-image-attribution). Hugging Face Dataset Repository. Configuration: `adm-ffhq-256`.

<a id="ref-9"></a>
[8] PyTorch. *ResNet50 — Torchvision Models Documentation*. [Official documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html)

<a id="ref-10"></a>
[9] Weights & Biases, *XAI Counterfactuals – Experimental Dashboard*. Available: https://forge.coreweave.com/wandb/pasqem-university-of-florence/xai-counterfactuals?nw=nwuserpasqem