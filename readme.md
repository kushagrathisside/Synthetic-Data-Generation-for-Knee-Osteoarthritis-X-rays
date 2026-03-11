# GAN-based Synthetic Data Generation for Knee Osteoarthritis X-rays

## Project Overview

This project implements a **Generative Adversarial Network (GAN) pipeline for synthesizing knee X-ray images** representing different stages of **Kellgren–Lawrence (KL) osteoarthritis severity grades**.

The primary goal is to generate **realistic synthetic knee X-ray images** that can be used for:

* data augmentation in medical imaging tasks
* training classifiers for osteoarthritis severity prediction
* studying generative modeling in medical datasets

The project explores multiple GAN variants, progressively improving training stability and conditional control over generated images.

The final architecture uses a **Conditional Wasserstein GAN with Gradient Penalty (WGAN-GP)** combined with **projection-based discrimination and balanced sampling**.

---

# Dataset

The dataset used in this project is:

**Knee Osteoarthritis Dataset with Severity**

Available on Kaggle:

https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity

Because of licensing restrictions, the dataset is **not included in this repository**.

Refer to `data/README.md` for detailed download and setup instructions.

---

# Project Structure

```id="project_structure"
project_root/
│
├── data/
│   └── raw/
│       └── train/
│           ├── 0/
│           ├── 1/
│           ├── 2/
│           ├── 3/
│           └── 4/
│
├── experiments/
│
├── notebooks/
│
├── src/
│   ├── build_dataset.py
│   ├── dataset.py
│   ├── enhancements.py
│   ├── preprocessing.py
│   ├── gan_models.py
│   ├── train_gan.py
│   ├── train_wgan.py
│   ├── train_conditional_wgan.py
│   ├── train_conditional_wgan_v2.py
│   ├── generate_images.py
│   ├── evaluate.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

---

# Environment Setup

## 1 Create Python Environment

Using venv:

```id="env_setup"
python -m venv venv
source venv/bin/activate
```

On Windows:

```id="env_windows"
venv\Scripts\activate
```

---

## 2 Install Dependencies

Install required libraries:

```id="install_deps"
pip install -r requirements.txt
```

Key dependencies include:

* PyTorch
* OpenCV
* NumPy
* tqdm
* matplotlib
* scikit-image

---

# Data Preparation

After downloading the dataset from Kaggle, organize the data as:

```id="data_structure"
data/raw/train/
├── 0/
├── 1/
├── 2/
├── 3/
└── 4/
```

Each folder corresponds to a **Kellgren–Lawrence grade**.

| Label | Description |
| ----- | ----------- |
| 0     | Normal      |
| 1     | Doubtful OA |
| 2     | Mild OA     |
| 3     | Moderate OA |
| 4     | Severe OA   |

---

# Image Preprocessing

All preprocessing is implemented in:

```
src/preprocessing.py
src/enhancements.py
```

## A. Image Loading

Images are loaded using OpenCV in grayscale:

```
cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
```

---

## B. Resizing

Images are resized to:

```
256 × 256
```

This resolution balances **detail preservation and GPU memory usage**.

---

## C. Normalization

Images are normalized to:

```
[-1, 1]
```

which matches the generator output activation (`tanh`).

---

## D. Enhancement Techniques

Several preprocessing techniques are available:

### a. Histogram Equalization

Improves global contrast across the image.

---

### b. CLAHE (Contrast Limited Adaptive Histogram Equalization)

Enhances local contrast and improves bone edge visibility.

This was the **most useful technique for knee X-rays**.

---

### c. Gaussian Denoising

Removes high-frequency noise from the images.

---

### d. Sharpening

Enhances edges of bone structures.

---

### e. Unsharp Masking

Enhances fine structural details.

These techniques can be selected during training to evaluate their effect on generative performance.

---

# Handling Class Imbalance

The dataset has strong imbalance:

| Grade | Samples |
| ----- | ------- |
| KL0   | ~2286   |
| KL1   | ~1046   |
| KL2   | ~1516   |
| KL3   | ~757    |
| KL4   | ~173    |

To prevent the GAN from ignoring rare classes, **WeightedRandomSampler** is used.

```
sample weight = 1 / class frequency
```

This ensures balanced sampling across KL grades during training.

---

# GAN Architectures

Several GAN architectures were explored during the development process.

---

### 1. Baseline GAN (DCGAN-style)

Implemented in:

```
train_gan.py
```

Architecture:

Generator:

```
z → ConvTranspose layers → image
```

Discriminator:

```
image → Conv layers → real/fake
```

Loss:

```
Binary Cross Entropy
```

Limitations:

* unstable training
* mode collapse
* weak structural generation

---

### 2. Wasserstein GAN (WGAN)

Implemented in:

```
train_wgan.py
```

Improvements:

* Wasserstein loss
* improved gradient flow
* reduced mode collapse

---

### 3. WGAN with Gradient Penalty (WGAN-GP)

Adds gradient penalty:

```
λ * (||∇D(x)|| − 1)²
```

Benefits:

* stable training
* smoother convergence
* better image quality

---

### 4. Conditional WGAN

Implemented in:

```
train_conditional_wgan.py
```

Generator input:

```
noise vector z
+ label embedding
```

Discriminator input:

```
image
+ label information
```

This allows generation of images corresponding to specific KL grades.

---

### 5. Conditional WGAN v2 (Final Model)

Implemented in:

```
train_conditional_wgan_v2.py
```

Key improvements:

### Projection Discriminator

Instead of concatenating labels to the image, the discriminator evaluates:

```
D(x,y) = f(x) + <φ(x), e(y)>
```

where:

* φ(x) = image feature representation
* e(y) = label embedding

This improves **label-image consistency**.

---

### Improved Generator Conditioning

Label embeddings are concatenated with the latent vector:

```
[z ; embedding(label)]
```

This strengthens conditional generation.

---

### Spectral Normalization

Applied to discriminator layers to stabilize training.

---

# Training Procedure

Training uses:

```
Wasserstein loss
Gradient penalty
Projection discriminator
Balanced class sampling
```

Typical training configuration:

```
epochs: 120
batch size: 64
latent dimension: 128
learning rate: 5e-5
critic steps: 5
```

---

# Running Training

Example command:

```id="run_training"
python src/train_conditional_wgan_v2.py \
--data_dir data/raw/train \
--epochs 120 \
--batch_size 64 \
--latent_dim 128 \
--num_classes 5 \
--lr 5e-5 \
--exp_name conditional_wgan_v2
```

Outputs will be saved in:

```
experiments/<experiment_name>/
```

---

# Training Monitoring

During training, the following are saved:

```
experiments/<exp_name>/images/
```

These images show generator outputs at different epochs.

Monitoring metrics include:

```
D_loss
G_loss
Wasserstein distance
Gradient penalty
```

---

# Generating Synthetic Images

Once a generator is trained, synthetic images can be generated using:

```id="generate_images_cmd"
python src/generate_images.py \
--model_path experiments/<exp_name>/models/generator_epoch_40.pth \
--num_images 5000
```

Images will be stored in:

```
experiments/synthetic/
```

These images can be used for:

* dataset augmentation
* classifier training
* visual inspection

---

# Evaluation

Evaluation utilities are provided in:

```
src/evaluate.py
```
Possible evaluation metrics include SSIM. 
Possible evaluation methods include:

* Fréchet Inception Distance (FID)
* Structural similarity metrics
* visual comparison with real images

---

# Notebooks

The `notebooks/` directory can be used for:

* visualizing preprocessing techniques
* exploring dataset samples
* inspecting generated images

Notebooks are optional and mainly intended for interactive experimentation.

---

# Experiments

All training outputs are stored under:

```
experiments/
```

Each experiment has its own directory containing:

* model checkpoints
* generated samples
* synthetic datasets

Refer to `experiments/README.md` for more details.

---

# Hardware

The project was tested using:

```
NVIDIA RTX 4060 (8GB VRAM)
```

Typical GPU usage during training:

```
2–4 GB VRAM
```

---

# Future Improvements

Potential improvements include:

* Progressive GAN training
* Diffusion models for medical image synthesis
* StyleGAN-based architectures
* quantitative evaluation with FID / SSIM
* conditional latent space exploration

---

# License

This repository contains **research and educational code**.

The dataset is subject to the Kaggle dataset license and must be downloaded separately.
