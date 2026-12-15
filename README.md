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

### 1. Create and activate a virtual environment

The project uses Python 3.10.

```bash
python3.10 -m venv XAIvenv
source XAIvenv/bin/activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-alibi.txt
```

### 3. Prepare the datasets

The original images are not included in the repository and must be downloaded separately.

Organize the dataset using the following structure:

```text
data/
├── fake/       # StyleGAN2-generated face images
└── real/       # Real FFHQ face images
```

The folder names define the class labels:
- `fake`: 0
- `real`: 1

Images are loaded using `torchvision.datasets.ImageFolder`.

### 4. Train the ResNet50 classifier

Run the classifier training pipeline:

```bash
python -m src.train
```

The dataset is automatically split into training (70%), validation (15%) and test (15%) sets using stratified sampling.

The best checkpoint, selected according to validation loss, is saved in:

```text
checkpoints/
```

### 5. Prepare CFRL training data

Run the VAE reconstruction audit and latent-space preprocessing:

```bash
python -m src.cfrl.prepare_data
```

The script:
- Loads the trained ResNet50 and pretrained Stable Diffusion VAE.
- Encodes and reconstructs the training images.
- **Identifies correctly classified images whose predictions remain unchanged after VAE reconstruction.**
- Selects a balanced subset of the two classes.
- Computes latent-space normalization parameters.

Only the selected latent representations and their associated metadata are saved. Original images are reused directly from `data/`, avoiding unnecessary duplication.

### 6. Train CFRL

Set the desired CFRL hyperparameters in `src/config.py`, including the number of training steps, batch size, replay buffer size, sparsity and consistency coefficients.

Set `CFRL_BUNDLE_DIR = None` to use the original dataset and the latent archive prepared in the previous step.

Run:

```bash
python main.py
```

The trained Actor, run configuration and training logs are saved under `checkpoints/`.

At the end of training, CFRL is evaluated on a separate set of images not used during training. Evaluation metrics and counterfactual examples are saved under `results/cfrl_evaluation/`.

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
├── cfrl_transfer_20261130/        
│   ├── checkpoints/
│   │   └── resnet50_exp10_scheduler_earlystop.pth
│   ├── data/
│   │   └── cfrl_train/
│   │       ├── fake/
│   │       └── real/
│   ├── results/
│   │   └── cfrl_training_latents.npz
│   └── manifest.csv
│
├── checkpoints/                   # Model checkpoints
│   ├── resnet50_exp10_scheduler_earlystop.pth
│   └── <run_name>/                 # CFRL training outputs
│       ├── actor.pth
│       └── ...
│
├── data/                           
│   ├── adm_ffhq_256/               # ADM-generated face images
│   ├── fake/                       # StyleGAN2-generated faces
│   └── real/                       # Real FFHQ faces
│
├── results/                        # Experimental results
│   ├── cfrl_training_latents.npz   # Prepared CFRL latent representations
│   └── cfrl_evaluation/            # Evaluation metrics and visualizations
│
├── src/                            
│   │
│   ├── cfrl/                       
│   │   ├── data.py                 # CFRL dataset loading
│   │   ├── evaluate.py             # Counterfactual evaluation
│   │   ├── generalization.py       # Cross-generator evaluation
│   │   ├── models.py               # Actor-Critic and VAE architecture
│   │   ├── predictor.py            # Classifier prediction interface
│   │   ├── prepare_data.py         # VAE audit and latent preprocessing
│   │   ├── train.py                # CFRL training pipeline
│   │   └── utils.py                # CFRL utility functions
│   │
│   ├── config.py                   # Project configuration
│   ├── dataset.py                  # Dataset loading and preprocessing
│   ├── models.py                   # ResNet50 architecture
│   ├── train.py                    # ResNet50 training pipeline
│   └── utils.py                    # General utility functions
│
├── wandb/                          # Weights & Biases logs
│
├── download_adm.py                 # ADM-FFHQ dataset download script
├── main.py                         # CFRL training entry point
│
├── requirements.txt                # Main dependencies
├── requirements-alibi.txt          # Alibi-specific dependencies
│
├── .gitignore
└── README.md
```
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

## 2.1 Counterfactual Explanations [[4]](#ref-4)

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

## 2.2 Counterfactuals with Reinforcement Learning (CFRL) [[1]](#ref-1)

The CFRL framework, proposed addresses the generation of counterfactuals through Reinforcement Learning.

Traditional approaches generally require a separate optimization procedure for each input instance. CFRL instead learns a counterfactual generator that can produce explanations for multiple instances through a single forward pass.

The framework introduces firstly a **pretrained autoencoder**. Given an input image $x$, the encoder produces a latent representation:

$$
z = enc(x).
$$

Rather than directly modifying the original image, the counterfactual generator operates in the latent space in a **low-dimensional space**. Its output is then decoded into the image space:

$$
z_{CF} = \mu(s),
$$

$$
x_{CF} = dec(z_{CF}),
$$

where $\mu$ is the Actor network and $s$ represents the information provided to the generator, including the original latent representation and the source and target predictions.

The Actor is trained using **Deep Deterministic Policy Gradient (DDPG)**, an off-policy Actor-Critic algorithm designed for continuous action spaces.

The two components have different roles:

- **Actor:** learns a policy that generates the counterfactual latent representation.
- **Critic:** estimates the expected reward associated with the Actor's output.

During training, the generated counterfactual is evaluated by the black-box classifier. Its prediction provides the **reward** signal, encouraging the Actor to produce instances belonging to the desired target class.

DDPG uses a **replay buffer** to store previous experiences and reuse them during training. The Critic is updated to estimate the observed rewards, while the Actor is optimized to maximize the Critic's output.

In addition to the classification reward, CFRL introduces two regularization terms:

- **Sparsity loss:** penalizes differences between the original instance and its counterfactual.
- **Consistency loss:** encourages the decoded counterfactual to preserve its latent representation when passed through the encoder again.

The Actor's objective can therefore be summarized as:

$$
\mathcal{L}_{Actor}
=
\mathcal{L}_{reward}
+
\lambda_s\mathcal{L}_{sparsity}
+
\lambda_c\mathcal{L}_{consistency},
$$


An important characteristic of CFRL is that the classifier is treated as a black box: its internal gradients are not required. The model is queried to evaluate the generated counterfactuals, and its predictions provide the feedback used during training.

### Actor-Critic Architecture and DDPG

Counterfactual generation is a **one-step Markov Decision Process (MDP)**: a single action generates a counterfactual, from which a reward is immediately obtained.

Two neural networks are trained simultaneously:

- **Actor** $\mu_{\theta}$: generates the latent representation of the counterfactual.
- **Critic** $Q_{\phi}$: estimates the reward associated with a given state-action pair.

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

The Actor is optimized to generate counterfactual representations that maximize the reward estimated by the Critic:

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

Network updates are performed after the initial warm-up period, according to the training configuration.

**After training**

The Critic and replay buffer are no longer required. Counterfactual explanations can be generated using the pretrained autoencoder, the classifier and the trained Actor through a single forward pass:

$$
x_{CF}
=
D\left(
\mu_{\theta}(E(x),y_M,y_T)
\right)
$$

Unlike conventional optimization-based counterfactual methods, CFRL does not require solving a new optimization problem for every input instance.



### Counterfactual Generation Procedure

**Input:** Original image $x$, target class $y_T$, classifier $M$.

**Output:** Counterfactual image $x_{CF}$.

1. Load pretrained Encoder $E$, Decoder $D$ and trained Actor $\mu_\theta$.
2. Compute latent representation: $z=E(x)$.
3. Compute original prediction: $y_M=M(x)$.
4. Generate counterfactual latent representation:

   $$z_{CF}=\mu_\theta(z,y_M,y_T)$$

5. Decode the counterfactual:

   $$x_{CF}=D(z_{CF})$$

6. Return $x_{CF}$.

Once CFRL has been trained, counterfactual explanations can be generated without further optimization. Each counterfactual is obtained through a single forward pass. The trained Actor directly generates counterfactual representations.

---

# 3. Methodology

## 3.1 Overall Architecture

The project combines three main components:

- **ResNet50:** binary classifier distinguishing real and synthetic faces
- **Stable Diffusion VAE:** pretrained encoder-decoder used to represent images in a latent space
- **CFRL (DDPG Actor-Critic):** generates counterfactual latent representations

During CFRL training, the pretrained ResNet50 and VAE remain frozen, while the Actor and Critic are optimized.

At inference, the trained Actor generates counterfactual latent representations, which are decoded into images without requiring further optimization.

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

## 3.2 ResNet50 Classifier [[9]](#ref-15)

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

The classifier is subsequently used as a black-box model by CFRL to evaluate counterfactual images and compute the corresponding reward.

## 3.3 Pretrained VAE [[7]](#ref-15)

- **Model:** Stable Diffusion VAE
- **Architecture:** pretrained AutoencoderKL (Encoder + Decoder)
- **Input:** RGB images, $3 \times 224 \times 224$, normalized from $[0,1]$ to $[-1,1]$
- **Latent representation:** $4 \times 28 \times 28 = 3136$ features (48 times fewer values than the original image)
- **Encoding:** posterior mean
- **Latent normalization:** feature-wise min-max normalization using training-set statistics
- **Decoding:** inverse latent normalization followed by VAE reconstruction
- **Training:** Encoder and Decoder frozen; no fine-tuning
- **Sample selection:** only correctly classified images are stored

- **Class balancing:** equal number of fake and real samples, selected using a fixed random seed.
- **Output:** selected latent representations, labels and original image indices


## 3.4 CFRL Implementation

- **Framework:** `alibi.explainers.CounterfactualRL`

- **Input:** RGB images, $(N,224,224,3)$, values in $[0,1]$

- **Encoder:** `encoder_preprocessor` + `VAEEncoder` + `NormalizedEncoder`: RGB image (NHWC, $[0,1]$) $\rightarrow$ VAE input (NCHW, $[-1,1]$) $\rightarrow$ normalized latent vector

- **Actor input (state):** 3,140-dimensional vector:
  - Original normalized latent representation (3,136 features)
  - Original predicted class $y_M$ (2-dimensional one-hot encoding)
  - Target class $y_T$ (2-dimensional one-hot encoding)

- **Actor output (action):** 3,136-dimensional normalized latent representation $z_{CF}$

- **Critic input:** concatenation of state and action (6,276 features)

- **Critic output:** scalar Q-value, $Q(s,a)$

- **Decoder:** `NormalizedDecoder` + `VAEDecoder` + `decoder_inv_preprocessor`: normalized latent vector $\rightarrow$ denormalized latent $\rightarrow$ decoded image (NCHW, $[-1,1]$) $\rightarrow$ RGB image (NHWC, $[0,1]$).

- **Reward function:** `get_cfrl_reward(CFRL_REWARD_TYPE)`

- **Consistency loss:** custom `latent_consistency_loss` (MSE)

- **Training:** `CounterfactualRL.fit()`

- **Frozen components:** pretrained ResNet50 and VAE. Only Actor and Critic are optimized



## 3.5 Counterfactual Generation Pipeline

**Input:** Original RGB image, $(224,224,3)$, values in $[0,1]$.

1. **Prediction:** `ResNetPredictor(X)` computes the original class probabilities and prediction $y_M$

2. **Target selection:** $y_T=1-y_M$ (opposite class, one-hot encoded)

3. **Encoding:** `encoder_preprocessor` + `VAEEncoder` + `NormalizedEncoder` produce the normalized latent representation

4. **State construction:** concatenation of $z_{norm}$, $y_M$ and $y_T$ (3,140 features)

5. **Generation:** trained Actor produces $z_{CF}$ (3,136 features)

6. **Decoding:** `NormalizedDecoder` + `VAEDecoder` + `decoder_inv_preprocessor` reconstruct the counterfactual image

7. **Evaluation:** `ResNetPredictor(X_{CF})` computes the counterfactual class probabilities

**Output:**
- Counterfactual RGB image: $(224,224,3)$

- Predicted class probabilities: $[P(fake\mid x_{CF}),P(real\mid x_{CF})]$

---

# 4. Experimental Setup

All experiments were tracked using **Weights & Biases (W&B)**  [[10]](#ref-15). Training configurations, learning curves and evaluation metrics were logged to the same project.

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

- **Dataset:** FFHQ real images and StyleGAN2-generated fake images.
- **Classes:** fake (0), real (1).
- **Image resolution:** 224 × 224 RGB.
- **ResNet50 split:** stratified 70/15/15 (training, validation, test).
- **VAE reconstruction audit:** performed on the ResNet50 training split using `src/cfrl/prepare_data.py`.
- **CFRL dataset:** correctly classified and reconstruction-stable images, selected and balanced between classes.
- **CFRL split:** stratified 90/10 (training, validation).
- **Random seed:** 42.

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

The main comparison focuses on the effect of the reward definition while keeping the other principal hyperparameters fixed.

**Saved outputs:** evaluation metrics (`metrics.json`), counterfactual examples (`examples.png`) and generated counterfactual arrays (`counterfactuals.npz`), under `results/cfrl_evaluation/`.

---

# 7. Evaluation Metrics

The classifier and counterfactual explanations are evaluated using different metrics. All pixel-based metrics are computed on RGB images normalized to $[0,1]$.

## 7.1 Classifier Performance

The ResNet50 classifier is evaluated using **Accuracy**, measured on the held-out test set.

$$
\text{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}(\hat{y}_i=y_i)
$$

- **Measures:** proportion of correctly classified images.
- **Best value:** 1 (100%).
- **Worst value:** 0 (0%).

Training and validation accuracy are also monitored during training.

*Note: Precision, recall, F1-score and confusion matrices are not explicitly computed by the current evaluation pipeline.*

## 7.2 Counterfactual Validity

Validity measures the proportion of generated counterfactuals classified as the desired target class by the ResNet50.

$$
\text{Validity} =
\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\left[
\arg\max_k f_k(x_{CF}^{(i)})=y_T^{(i)}
\right]
$$

- **Measures:** percentage of counterfactuals successfully reaching the target class.
- **Best value:** 1 (100%).
- **Worst value:** 0 (0%).

Validity is also reported separately for fake and real target classes to identify possible differences between them.

## 7.3 Target Confidence

Target confidence measures the average probability assigned by the classifier to the requested target class.

$$
\text{Target Confidence} =
\frac{1}{N}\sum_{i=1}^{N}
f_{y_T^{(i)}}(x_{CF}^{(i)})
$$

- **Measures:** average classifier confidence in the target class.
- **Best value:** 1.
- **Worst value:** 0.

Unlike validity, this metric considers the predicted probability rather than only the final class assignment. It is averaged over all generated counterfactuals, including invalid ones.

## 7.4 Sparsity and Pixel Distances

These metrics measure the differences between original images and their corresponding counterfactuals.

**Pixel L1 (Mean Absolute Error)**

$$
L1 =
\frac{1}{N}\sum_{i=1}^{N}
\frac{1}{3HW}
\sum_{h,w,c}
|x_{hwc}^{(i)}-x_{CF,hwc}^{(i)}|
$$

- **Measures:** average absolute pixel-wise difference.
- **Best value:** 0 (identical images).
- **Worst value:** 1 (maximum possible difference).

**Pixel L1 (Valid Only)**

The same metric computed exclusively on valid counterfactuals:

$$
L1_{\text{valid}} =
\frac{1}{N_{\text{valid}}}
\sum_{i:\,\text{valid}_i=1} L1_i
$$

- **Measures:** average image difference considering only successful counterfactuals.
- **Best value:** 0.
- **Worst value:** 1.
- Undefined if no valid counterfactuals are generated.

**Pixel RMSE (Root Mean Squared Error)**

$$
RMSE =
\sqrt{
\frac{1}{3NHW}
\sum_{i,h,w,c}
(x_{hwc}^{(i)}-x_{CF,hwc}^{(i)})^2
}
$$

- **Measures:** pixel-wise differences, assigning greater weight to larger deviations.
- **Best value:** 0.
- **Worst value:** 1.

**Changed Pixel Fraction**

$$
CPF =
\frac{1}{NHW}
\sum_{i,h,w}
\mathbb{1}\left[
\max_c |x_{hwc}^{(i)}-x_{CF,hwc}^{(i)}|>\tau
\right]
$$

where $\tau=0.05$ is the pixel variation threshold.

- **Measures:** proportion of spatial pixel locations where at least one RGB channel changes beyond the threshold.
- **Best value:** 0 (no changed pixels).
- **Worst value:** 1 (all pixels changed).

Lower pixel distances and changed pixel fractions indicate greater proximity to the original image, provided that counterfactual validity is maintained.

## 7.5 Color Distribution Analysis

Color histograms can provide an additional visual comparison of the chromatic distributions of original and counterfactual images.

In the CIELAB color space, the three channels represent:

- **L\*:** lightness, from black to white.
- **a\*:** green-to-red chromatic component.
- **b\*:** blue-to-yellow chromatic component.

For each channel, a normalized histogram represents the proportion of pixels falling within each intensity interval.

Comparing the original and counterfactual histograms helps identify global changes in brightness and color distribution.

Greater histogram overlap indicates more similar global color distributions. However, this is a qualitative diagnostic rather than a standalone measure of image similarity.

*Note: CIELAB histogram analysis is not currently included in the automated evaluation pipeline.*

## 7.6 Metric Limitations

- **Accuracy:** measures classification performance but does not guarantee generalization to unseen image generators.
- **Validity:** depends on the ResNet50 predictions and does not establish that the generated image is realistic.
- **Target confidence:** measures the classifier's predicted probability, not its actual calibration or certainty.
- **Pixel distances:** quantify numerical differences but do not necessarily reflect perceptual or semantic similarity.
- **Changed pixel fraction:** depends on the selected threshold and does not measure the magnitude of changes beyond it.
- **Color histograms:** describe global color distributions but ignore the spatial arrangement of image features.

High validity alone does not guarantee a good counterfactual. The evaluation therefore considers validity and image proximity together.

---

# 8. Results and Discussion

## 8.1 ResNet50 Classification Results

[Training and test performance.]

## 8.2 CFRL Experimental Results

[Comparison between the different CFRL configurations.]

## 8.3 Counterfactual Examples

[Visual examples and qualitative analysis.]

## 8.4 Quantitative Evaluation

[Tables and plots summarizing the evaluation metrics.]

## 8.5 Color Distribution Analysis

[Interpretation of the chromatic differences.]

## 8.6 Discussion

[Critical interpretation of the results and comparison between experimental configurations.]

---

# 9. Cross-Generator Generalization

## 9.1 Motivation

[Introduce the problem of generator-specific biases and cross-generator generalization.]

## 9.2 ADM-FFHQ-256 Dataset

[Dataset source, characteristics and selection procedure.]

## 9.3 Experimental Protocol

[Evaluation of the pretrained ResNet50 and CFRL Actor on ADM-generated images.]

## 9.4 ResNet50 Results

[Classification performance on the alternative generator.]

## 9.5 CFRL Results

[Counterfactual validity, target confidence and pixel-level metrics.]

## 9.6 Qualitative Analysis

[Visual comparison of original images, counterfactuals and differences.]

## 9.7 Discussion

[Interpretation of classifier generalization, CFRL transferability and semantic limitations of the generated counterfactuals.]

---

# 10. Limitations and Conclusions

## 10.1 Main Findings

[Summarize the main experimental findings.]

## 10.2 Limitations

[Discuss dataset limitations, classifier dependence, counterfactual realism and evaluation constraints.]

## 10.3 Conclusions

[Summarize what the project demonstrates and what cannot be concluded.]

## 10.4 Future Developments

[Possible improvements and further research directions.]

---

# References

<a id="ref-1"></a>
[1] Samoilescu, R.-F., Van Looveren, A., & Klaise, J. (2021). [*Model-agnostic and Scalable Counterfactual Explanations via Reinforcement Learning*](https://arxiv.org/abs/2106.02597). arXiv:2106.02597. PDF.

<a id="ref-2"></a>
[2] Seldon Technologies. [*Alibi Explain – Counterfactuals with Reinforcement Learning (CFRL)*](https://docs.seldon.ai/alibi-explain/explanations/methods/cfrl). Alibi Documentation.

<a id="ref-3"></a>
[3] Seldon Technologies. [*Alibi Explain – Counterfactual Instances*](https://docs.seldon.ai/alibi-explain#id-4.-counterfactual-instances). Alibi Documentation.

<a id="ref-4"></a>
[4] Molnar, C. [*Interpretable Machine Learning – Counterfactual Explanations*](https://christophm.github.io/interpretable-ml-book/counterfactual.html). Online Book.

<a id="ref-5"></a>
[5] NVIDIA Research. [*StyleGAN2 – Official Implementation*](https://github.com/NVlabs/stylegan2). GitHub Repository.

<a id="ref-6"></a>
[6] NVIDIA Research. [*Flickr-Faces-HQ (FFHQ) Dataset*](https://github.com/NVlabs/ffhq-dataset). GitHub Repository.

<a id="ref-7"></a>
[7] Stability AI. [*SD-VAE-FT-MSE*](https://huggingface.co/stabilityai/sd-vae-ft-mse). Hugging Face Model Repository.

<a id="ref-8"></a>
[8] kaikaiyao. [*FFHQ Image Attribution*](https://huggingface.co/datasets/kaikaiyao/ffhq-image-attribution). Hugging Face Dataset Repository. Configuration: `adm-ffhq-256`.

<a id="ref-9"></a>
[9] PyTorch. *ResNet50 — Torchvision Models Documentation*  
[Official documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html)

<a id="ref-10"></a>
[10] Weights & Biases, *XAI Counterfactuals – Experimental Dashboard*. Available: https://forge.coreweave.com/wandb/pasqem-university-of-florence/xai-counterfactuals?nw=nwuserpasqem