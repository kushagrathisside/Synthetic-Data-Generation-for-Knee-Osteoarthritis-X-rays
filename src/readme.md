# Source Code (`src/`) Folder

The `src/` directory contains the core implementation of the project, including dataset handling, preprocessing utilities, model architectures, training scripts, and evaluation tools.

All major components required to train and evaluate the generative models are implemented inside this folder.

---

## Purpose

The `src/` folder organizes the codebase into modular components that handle:

* dataset loading
* image preprocessing and enhancement
* GAN model architectures
* training pipelines
* synthetic image generation
* evaluation utilities

This modular structure makes the project easier to maintain, extend, and experiment with.

---

## Directory Structure

Example structure:

```id="src_structure"
src/
├── build_dataset.py
├── dataset.py
├── enhancements.py
├── evaluate.py
├── gan_models.py
├── generate_images.py
├── preprocessing.py
├── train_gan.py
├── train_wgan.py
├── train_conditional_wgan.py
├── train_conditional_wgan_v2.py
└── utils.py
```

---

## File Descriptions

### `build_dataset.py`

Utility script used for preparing or organizing the dataset structure if needed.

Typical responsibilities may include:

* restructuring downloaded datasets
* organizing class folders
* preparing training directories

---

### `dataset.py`

Implements the custom **PyTorch Dataset class** used during training.

Responsibilities include:

* loading knee X-ray images
* reading class labels from folder structure
* applying preprocessing and enhancement
* converting images to PyTorch tensors

This file acts as the interface between the raw dataset and the training pipeline.

---

### `enhancements.py`

Contains implementations of image enhancement techniques used during preprocessing.

Implemented techniques include:

* Histogram Equalization
* CLAHE (Contrast Limited Adaptive Histogram Equalization)
* Gaussian Denoising
* Image Sharpening
* Unsharp Masking

These methods can be optionally applied to improve contrast and highlight bone structures in X-ray images.

---

### `preprocessing.py`

Contains preprocessing utilities used before feeding images into the model.

Typical steps include:

* resizing images
* normalization to the range `[-1, 1]`
* image format conversions

These transformations ensure compatibility with GAN training.

---

### `gan_models.py`

Defines the neural network architectures used in the project.

This includes:

* Generator architecture
* Discriminator architecture
* Conditional GAN components

The models are implemented using **PyTorch** and are designed for generating grayscale knee X-ray images.

---

### `train_gan.py`

Training script for the **baseline GAN model**.

This script trains a standard GAN architecture on the knee X-ray dataset and serves as the initial baseline experiment.

---

### `train_wgan.py`

Implements training using **Wasserstein GAN (WGAN)** techniques.

Compared to vanilla GAN training, WGAN improves stability by using:

* Wasserstein loss
* improved gradient behavior

This script was used as an intermediate experiment to stabilize training.

---

### `train_conditional_wgan.py`

Training script for the **Conditional WGAN model**.

In this setup:

* the generator receives both noise and class labels
* the discriminator evaluates image–label consistency

This allows the model to generate knee X-ray images corresponding to specific **Kellgren–Lawrence grades**.

---

### `train_conditional_wgan_v2.py`

An improved version of the conditional WGAN training pipeline.

Enhancements include:

* improved conditioning strategy
* projection-based discriminator
* improved training stability

This version represents the latest experimental configuration.

---

### `generate_images.py`

Script used to generate synthetic knee X-ray images using a trained generator model.

Typical usage:

```id="generate_example"
python src/generate_images.py \
--model_path experiments/conditional_wgan/models/generator_epoch_40.pth \
--num_images 5000
```

Generated images are saved to the `experiments/synthetic/` directory.

---

### `evaluate.py`

Contains utilities for evaluating generated images.

Possible evaluation methods include:

* Fréchet Inception Distance (FID)
* structural similarity metrics
* visual comparison against real images

This script helps quantify the quality of generated samples.

---

### `utils.py`

Contains helper functions used across the project.

Examples include:

* saving generated image grids
* logging utilities
* visualization helpers

These functions simplify repeated operations used in training scripts.

---

## Notes

* All training scripts assume that the dataset is located in `data/raw/train/`.
* Models and generated outputs are automatically stored in the `experiments/` directory.
* The codebase is designed to allow easy experimentation with different GAN architectures and training strategies.
